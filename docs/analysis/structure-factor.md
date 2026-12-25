# Structure factor

The static structure factor S(q) describes how a structure scatters X-rays, neutrons or
electrons at the wave number q. A crystal has sharp Bragg peaks, while a liquid or a glass
has broad maxima. In MDAPY it is the class `StructureFactor`, which computes it for a
periodic system, in total and for each pair of elements. There are two methods:

- The direct method sums over all wave vectors that fit the box. This sum is exact.
- The Debye method transforms the radial distribution function. It is meant for large
  systems, for which the exact sum takes too long.

```python
import numpy as np
from mdapy.analysis import StructureFactor
from mdapy.build import build_crystal, random_alloy

# a random Cu-Ni alloy on a disordered fcc lattice of 4 x 4 x 4 cubic cells
crystal = build_crystal("fcc", 3.6, elements="Cu", repeat=(4, 4, 4))
shake = np.random.default_rng(0).normal(0, 0.1, (len(crystal), 3))
disordered = crystal.with_columns(positions=crystal["positions"] + shake)
system = random_alloy(disordered, {"Cu": 0.5, "Ni": 0.5}, seed=0)

direct = StructureFactor(q_max=6.0, bins=60).compute(system)
direct.q, direct.s  # bin centers in 1/Å and S(q)
direct.faber_ziman["Ni", "Cu"]  # a Faber-Ziman partial factor
debye = StructureFactor(q_max=6.0, bins=60, method="debye", cutoff=7.2).compute(system)
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, ax = plot.figure("single")
    plot.structure_factor(direct, ax=ax)
    plot.save(fig, "images/structure-factor", formats=("png",))
```

![Structure factor](images/structure-factor.png)

*The structure factor of the disordered alloy, computed with the direct method. The peaks
are the (111), (200), (220) and (311) reflections of fcc at $q = 2\pi\sqrt{h^2+k^2+l^2}/a$
= 3.02, 3.49, 4.94 and 5.79 Å⁻¹, where $(hkl)$ are the Miller indices of the reflection
and $a$ is the lattice constant. Between the peaks $S(q)$ stays below 0.3.*

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `q_max` | float64 | | 1/Å | largest $\lvert \mathbf q \rvert$ |
| `bins` | int32 | 200 | | number of bins of equal width from 0 to `q_max` |
| `method` | str | `"direct"` | | `"direct"` for the sum over the wave vectors that fit the box, `"debye"` for the transform of the radial distribution function |
| `cutoff` | float64 | `None` | Å | with the Debye method, the largest distance of the radial distribution function; default half the length of the longest lattice vector |
| `weight` | str | `None` | | with the direct method, a column of one value per atom, a component or an expression over the columns, that weighs each atom; the magnetic moments, for example, give the [magnetic structure factor](#weighted-by-a-property-of-the-atoms); by default each atom weighs 1 |

`compute(system, *, neighbors=None, progress=None, cancel=None)` takes the [arguments of
every analysis](index.md#parameters). The box must be periodic in every direction. Only
the Debye method accepts a neighbor list, whose cutoff must be at least `cutoff`. The
partial factors need an `element` column.

**Cost.** The time of the direct method grows with the number of atoms times the number of
wave vectors. A box of volume $V$ has about $q_\text{max}^3 V / (12\pi^2)$ of them, so the
time grows with the square of the system size. The Debye method costs as much as a radial
distribution function up to `cutoff`. For a large system, set `cutoff` well below its
default of half the box.

## Results

`compute` returns a `StructureFactorResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `q` | (bins,) float64 | bin centers in 1/Å |
| `edges` | (bins + 1,) float64 | bin edges in 1/Å |
| `s` | (bins,) float64 | S(q); with the direct method NaN in bins without wave vectors |
| `vectors` | (bins,) int64 or `None` | with the direct method, the number of wave vectors in each bin, one of each pair $\pm\mathbf q$ |
| `partial` | dict of (str, str) to (bins,) float64 | $S_{ab}(q)$ of each pair of elements `(a, b)`, `a` not after `b` by atomic number |
| `faber_ziman` | dict of (str, str) to (bins,) float64 | $A_{ab}(q)$, keyed as `partial`; empty with a `weight` |
| `method` | str | `"direct"` or `"debye"` |
| `pair(a, b)` | (bins,) float64 | $S_{ab}(q)$, with `a` and `b` in either order |

## Errors

The constructor raises `InvalidParameter`

- when `q_max` is not positive or `bins` is smaller than 1;
- when `method` is unknown;
- when `cutoff` is not positive, or is given with the direct method;
- when `weight` is given with the Debye method.

`compute` raises `InvalidParameter`

- when the box is not periodic in every direction;
- when `weight` does not give one finite number for each atom;
- when a neighbor list is given with the direct method, or does not fit;
- when the direct method would need more than 10<sup>8</sup> wave vectors, which would
  take several gigabytes of memory. Use a smaller `q_max` or the Debye method.

`pair` raises it when the result has no factor for the two elements.

## Weighted by a property of the atoms

With `weight`, each atom counts in the sums with the value of a column instead of 1. If
the column holds the magnetic moments of the atoms, the result is the magnetic structure
factor, which has peaks where the magnetic order scatters.

The example is antiferromagnetic bcc chromium, in which the moments at the corners of the
cubic cells are opposite to the moments at the centers. These moments scatter at (100),
where the atoms alone do not:

```python
import numpy as np
from mdapy.analysis import StructureFactor
from mdapy.build import build_crystal
from mdapy.visualization import plot

a = 2.88
chromium = build_crystal("bcc", a, elements="Cr", repeat=(6, 6, 6))
fractions = chromium["positions"] / a
corner = np.isclose(fractions, np.round(fractions)).all(axis=1)
chromium = chromium.with_columns(moment=np.where(corner, 0.6, -0.6))  # μB

atoms = StructureFactor(q_max=5.6, bins=280).compute(chromium)
magnetic = StructureFactor(q_max=5.6, bins=280, weight="moment").compute(chromium)

with plot.style():
    fig, ax = plot.figure("single")
    shown = np.isfinite(atoms.s)
    ax.plot(atoms.q[shown], atoms.s[shown] / len(chromium), label="atoms, S / N")
    ax.plot(magnetic.q[shown], magnetic.s[shown] / len(chromium) / 0.36,
            label="moments, S / N m²")  # fmt: skip
    ax.set_xlabel("q (1/Å)")
    ax.legend()
    plot.save(fig, "images/magnetic-structure-factor", formats=("png",))
```

![Magnetic structure factor](images/magnetic-structure-factor.png)

*The structure factor of the atoms of bcc chromium and that of their moments. The atoms
scatter at (110), (200) and (211) of the cubic cell, at $q$ = 3.09, 4.36 and 5.34 Å⁻¹. The
antiferromagnetic moments scatter at (100), (111) and (210), at $q$ = 2.18, 3.78 and
4.88 Å⁻¹, where the contributions of the atoms cancel.*

The moments can come from [DFT](../dft/dft.md) or from any other source, as long as a
column holds one moment for each atom. The weighted factor has the square of the unit of
the weight, here μB². At a Bragg reflection of the magnetic order it is $N m^2$, where $m$
is the size of the moments.

The result contains neither the form factor of the moments nor the polarization factor of
neutrons, which a comparison with an experiment needs. To see the correlation of the
moments in real space, compute the [spatial correlation](spatial-correlation.md) of their
column. It is the mean product of two moments as a function of their distance.

## Definition

Let $\rho_a(\mathbf q) = \sum_{j \in a} w_j e^{i\mathbf q \cdot \mathbf r_j}$ be the
density of element $a$ at the wave vector $\mathbf q$, where $w_j$ is the weight of atom
$j$ (1 without `weight`). With $N$ atoms,

$$
S(\mathbf q) = \frac{1}{N} \Big| \sum_j w_j e^{i\mathbf q \cdot \mathbf r_j} \Big|^2,
\qquad
S_{ab}(\mathbf q) = \frac{1}{N} \operatorname{Re}\big[\rho_a(\mathbf q)\, \rho_b(\mathbf q)^*\big],
$$

so that $S = \sum_a S_{aa} + 2 \sum_{a < b} S_{ab}$.

**Direct method.** The wave vectors of the box are
$\mathbf q = h\mathbf b_1 + k\mathbf b_2 + l\mathbf b_3$, where $\mathbf b$ are its
reciprocal vectors and $h$, $k$ and $l$ are integers. In each bin, MDAPY averages the
values of all wave vectors with $0 < |\mathbf q| \le q_\text{max}$ that fall into it. A
perfect crystal gives $N$ at its Bragg reflections and 0 elsewhere. An ideal gas gives 1.

**Debye method.** MDAPY computes the radial distribution function $g$ and its partial
functions $g_{ab}$ up to the cutoff $r_c$, in bins of 0.01 Å, and transforms them:

$$
S(q) = 1 + \frac{4\pi\rho}{q} \int_0^{r_c} r\, \big[g(r) - 1\big] \sin(qr)\, w(r)\, \mathrm dr ,
$$

Here $\rho = N / V$ is the number density. The window
$w(r) = \sin(\pi r / r_c) / (\pi r / r_c)$ reduces the ripples that the cutoff would
cause. The integral is computed as the sum over the bins at their centers. The same
formula with $g_{ab}$ gives $A_{ab}(q)$.

**Faber–Ziman factors.** The Faber–Ziman partial factors $A_{ab}$ tend to 1 at large $q$.
They are related to the partial factors $S_{ab}$ by

$$
A_{ab}(q) = \frac{S_{ab}(q) - x_a \delta_{ab}}{x_a x_b} + 1 ,
$$

with the fractions $x_a = N_a / N$, and with $\delta_{ab}$ equal to 1 for $a = b$ and 0
otherwise. OVITO uses the same conventions.

## Why the results differ from OVITO

The direct methods of MDAPY and OVITO agree. Both average over every pair of wave vectors
$\pm\mathbf q$ of the box. OVITO before 3.18 took only those with $h, k, l \ge 0$.

The Debye methods differ. OVITO transforms $g(r)$ and MDAPY transforms $g(r) - 1$, so that
the curve of OVITO contains one more term:

$$
\frac{4\pi\rho}{q} \int_0^{r_c} r \sin(qr)\, w(r)\, \mathrm dr ,
$$

This term is the transform of a uniform density inside $r_c$. It tells nothing about the
structure. It becomes very large at small $q$ for a large cutoff, and it decays with
ripples at large $q$. MDAPY leaves it out, so that at small $q$ its $S(q)$ shows only the
structure, and at large $q$ it tends to 1.

This example draws both curves for the alloy above:

```python
cutoff = 7.2
r = (np.arange(720) + 0.5) * 0.01  # the bins of the radial distribution function
window = np.sinc(r / cutoff)  # sin(πr/cutoff) / (πr/cutoff)
density = len(system) / system.box.volume
uniform = (
    4
    * np.pi
    * density
    / debye.q
    * (r * np.sin(np.outer(debye.q, r)) * window).sum(axis=1)
    * 0.01
)

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(debye.q, debye.s + uniform, label="with g(r), as OVITO")
    ax.plot(debye.q, debye.s, label="with g(r) − 1, mdapy")
    ax.set_xlabel("q (1/Å)")
    ax.set_ylabel("S(q)")
    ax.set_ylim(-2, 8)
    ax.legend()
    plot.save(fig, "images/structure-factor-ovito", formats=("png",))
```

![Debye structure factors with g(r) and with g(r) − 1](images/structure-factor-ovito.png)

*The Debye structure factor of the alloy from $g(r)$, as OVITO computes it, and from
$g(r) - 1$, as MDAPY does. The term that sets them apart reaches 40 at the smallest $q$.
Above 2 Å⁻¹ it is about 0.1 or less, and the two curves nearly agree.*

## See also

- OVITO has the same analysis as [Structure
  factor](https://docs.ovito.org/reference/pipelines/modifiers/structure_factor.html).

!!! quote "Please cite"
    For the partial factors, [Faber and Ziman (1965)](../reference/references.md#faber1965).
