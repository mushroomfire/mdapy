# Total scattering

A total scattering experiment with X-rays or neutrons measures the structure factor S(q)
of a glass, a liquid or a disordered crystal, and derives the pair distribution function
G(r) from it. This analysis computes both from the positions of the atoms, so that you can
compare a simulation with such an experiment.

The [structure factor](structure-factor.md) and the [radial distribution function](rdf.md)
count every atom equally. In an experiment the elements scatter with different strengths.
X-rays weigh each atom by its form factor, which is about its number of electrons at small
q. Neutrons weigh it by the scattering length of its nucleus, which differs from isotope
to isotope and can be negative.

In MDAPY it is the class
`mdapy.analysis.TotalScattering(radiation, q_max, bins=200, *, r_max=10.0, r_bins=500, method="direct", cutoff=None, weights=None)`.

The example compares X-rays and neutrons for liquid Cu–Zr. Its potential,
[`EAM.zhou`](../simulation/potentials/eam.md#potentials-of-zhou-johnson-and-wadley), was
not fitted to this alloy and serves only to show the functions:

```python
import numpy as np
from mdapy.analysis import TotalScattering
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.simulation import MolecularDynamics
from mdapy.visualization import plot

# a B2 crystal of Cu and Zr, melted at 2000 K, then ten frames of the liquid
cubic = build_crystal("bcc", 3.26, elements="Cu", repeat=(8, 8, 8))
zr = np.arange(len(cubic)) % 2 == 1  # the atoms at the centers of the cubes
crystal = cubic.with_columns(element=np.where(zr, "Zr", "Cu").tolist())
with MolecularDynamics(crystal, EAM.zhou(["Cu", "Zr"]), timestep=0.002) as md:
    md.velocities(4000, seed=1)
    md.run(3000, ensemble="nvt", temperature=2000)
    md.run(2000, ensemble="nvt", temperature=2000, save_every=200)
    frames = md.frames[1:]

seen = {}
for radiation, name in (("xray", "X-rays"), ("neutron", "neutrons")):
    analysis = TotalScattering(
        radiation, 12.0, 120, r_max=8.0, r_bins=160, method="debye"
    )
    results = [analysis.compute(frame) for frame in frames]
    seen[name] = (
        results[0].q, np.mean([r.s for r in results], axis=0),
        results[0].r, np.mean([r.pdf for r in results], axis=0),
    )  # fmt: skip

with plot.style():
    fig, (left, right) = plot.figure("double", 70, ncols=2)
    for name, (q, s, r, pdf) in seen.items():
        left.plot(q[q > 1.0], s[q > 1.0], label=name)
        right.plot(r, pdf, label=name)
    left.set_xlabel("q (1/Å)")
    left.set_ylabel("S(q)")
    right.set_xlabel("r (Å)")
    right.set_ylabel("G(r) (1/Å²)")
    left.legend()
    plot.save(fig, "images/total-scattering", formats=("png",))
```

![The total structure factor and pair distribution function of liquid Cu–Zr](images/total-scattering.png)

*The total structure factor and the pair distribution function of liquid Cu–Zr at 2000 K,
averaged over ten frames. For neutrons, copper and zirconium scatter about equally (7.72
and 7.16 fm). For X-rays, zirconium with 40 electrons scatters more than copper with 29.
The Zr–Zr pairs, which are farther apart, therefore count more, and the first peak of G(r)
moves outward, from about 2.8 to about 2.9 Å. S(q) is drawn only above 1 Å⁻¹. The Debye
method uses only pairs closer than half the box, which makes S(q) wrong at smaller q.*

`result.partial` contains the share of each pair of elements in S(q) − 1. At the main peak
of S(q), Zr–Zr contributes about 0.65 for X-rays and 0.46 for neutrons, and Cu–Cu about
0.37 and 0.54.

**Isotopes.** For heavy water, or any other isotope, give the scattering length yourself,
as in `weights={"H": 6.6681}`. [`mdapy.elements`](../reference/api/utilities.md) contains
the form factors, `xray_form_factors(elements, q)`, and the scattering lengths of the
elements and their isotopes, `neutron_scattering_lengths(elements, mass_numbers)`.

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `radiation` | str | | | `"xray"`, the form factors of neutral atoms, or `"neutron"`, the coherent scattering lengths of the natural elements |
| `q_max` | float64 | | 1/Å | largest q; at most 75.40 for X-rays, the range of their form factors |
| `bins` | int32 | 200 | | number of bins of q |
| `r_max` | float64 | 10.0 | Å | largest distance of the pair distribution function |
| `r_bins` | int32 | 500 | | number of bins of distance |
| `method` | str | `"direct"` | | how S(q) is computed, as for the [structure factor](structure-factor.md): the sum over the wave vectors of the box, or `"debye"`, the transform of the radial distribution function |
| `cutoff` | float64 | `None` | Å | with the Debye method, the largest distance of the radial distribution function that is transformed, as for the [structure factor](structure-factor.md#parameters) |
| `weights` | dict of str to float64 | `None` | electrons or fm | weights that replace the form factor or the scattering length of some elements |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). The system needs an `element` column, and the box
must be periodic in every direction. Only the Debye method accepts a neighbor list, whose
cutoff must be at least `r_max` and the cutoff of the Debye method.

## Results

`compute` returns a `TotalScatteringResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `q` | (bins,) float64 | bin centers in 1/Å |
| `s` | (bins,) float64 | the total structure factor S(q); with the direct method NaN in bins without wave vectors |
| `f` | (bins,) float64 | the total scattering F(q), in electrons² or fm² |
| `partial` | dict of (str, str) to (bins,) float64 | the share of each pair of elements `(a, b)` in S(q) − 1, `a` not after `b` by atomic number, with both orders counted; the shares add up to S(q) − 1 |
| `r` | (r_bins,) float64 | bin centers in Å |
| `g` | (r_bins,) float64 | the weighted radial distribution function |
| `pdf` | (r_bins,) float64 | the reduced pair distribution function G(r) in 1/Å² |
| `weights` | dict | the form factors of each element at `q`, or its scattering length |
| `radiation` | str | `"xray"` or `"neutron"` |
| `density` | float64 | number density in 1/Å³ |
| `transform(r=None, *, q_range=None, lorch=False)` | (len(r),) float64 | G(r) in 1/Å², computed from S(q) over the range `q_range` only, as an experiment that measures only this range gives it; with `lorch`, damped by the function of Lorch |

## Errors

The constructor raises `InvalidParameter`

- when `radiation` or `method` is unknown;
- when `q_max` is not positive, or is larger than 75.40 1/Å for X-rays;
- when `bins` or `r_bins` is smaller than 1, or `r_max` is not positive;
- when `cutoff` is not positive, or is given with the direct method.

`compute` raises `MissingProperty` when the system has no `element` column. It raises
`InvalidParameter`

- when the box is not periodic in every direction;
- when an element has no weight and `weights` does not give one: X-ray form factors end at
  Cf, and some elements such as Tc have no known scattering length;
- when the mean weight of the atoms is zero;
- when a neighbor list is given with the direct method, or does not fit.

`transform` raises `InvalidParameter` when `q_range` is not increasing, or reaches below
the first or above the last value of `q`.

## Definition

Let $x_a$ be the fraction of element $a$ and $w_a$ its weight. The weight is the form
factor $f_a(q)$ of [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995)
for X-rays, or the scattering length $b_a$ of [Rauch and Waschkowski
(2003)](../reference/references.md#rauch2003) for neutrons. With the mean weight
$\langle w \rangle = \sum_a x_a w_a$ and the [Faber–Ziman partial
factors](structure-factor.md#definition) $A_{ab}(q)$, the total scattering and the total
structure factor are

$$
F(q) = \sum_{a, b} x_a x_b\, w_a w_b \big[A_{ab}(q) - 1\big], \qquad
S(q) = 1 + \frac{F(q)}{\langle w \rangle^2},
$$

The sums are over ordered pairs of elements. S(q) tends to 1 at large q ([Faber and Ziman
1965](../reference/references.md#faber1965)).

**In real space.** The radial distribution functions $g_{ab}$ are weighted in the same
way:

$$
g(r) = \frac{\sum_{a,b} x_a x_b\, w_a w_b\, g_{ab}(r)}{\langle w \rangle^2},
\qquad G(r) = 4\pi\rho\, r\, \big[g(r) - 1\big],
$$

Here $\rho$ is the number density. For X-rays, the weights in real space are the form
factors at q = 0, which are the numbers of electrons, as in PDFgui.

**From a range of q.** An experiment measures S(q) only over a range of q. `transform`
computes G(r) from such a range, as experiments do ([Keen
2001](../reference/references.md#keen2001)):

$$
G(r) = \frac{2}{\pi} \int_{q_\text{min}}^{q_\text{max}} q\, \big[S(q) - 1\big]\,
\sin(qr)\, M(q)\, \mathrm dq ,
$$

With `lorch`, $M(q) = \sin(\pi q / q_\text{max}) / (\pi q / q_\text{max})$ is the function
of [Lorch (1969)](../reference/references.md#lorch1969), which reduces the ripples that
the end of the range causes. Otherwise $M = 1$.

**When S(q) is not useful.** The scattering lengths of some elements have opposite signs
and nearly cancel in the mean, for example those of Ni and Ti (10.3 and −3.37 fm). S(q) is
then divided by a small $\langle b \rangle^2$ and becomes much larger or smaller than 1.
F(q) shows such data better.

!!! quote "Please cite"
    [Faber and Ziman (1965)](../reference/references.md#faber1965), and for the
    weights [Waasmaier and Kirfel (1995)](../reference/references.md#waasmaier1995)
    or [Rauch and Waschkowski (2003)](../reference/references.md#rauch2003).

## See also

- The [structure factor](structure-factor.md) and the [radial distribution
  function](rdf.md) count every atom equally.
- The [powder diffraction](powder-diffraction.md) pattern shows the Bragg peaks of a
  crystal by the angle 2θ.
- [Structures from measured scattering](../simulation/structure-refinement.md) finds
  structures whose S(q) or G(r) agrees with a measurement.
