# Nanoporous structures

Dealloying, for example of silver from a gold–silver alloy, leaves a nanoporous metal, in
which a solid of thin ligaments and the pores between them both run through the whole
sample. `build_porous` builds such a bicontinuous structure from any solid: it keeps the
atoms where a periodic field is lowest and removes the others. The solid can be a crystal,
a [polycrystal](polycrystals.md) or a glass.

```python
import numpy as np
from mdapy.analysis import ClusterAnalysis, SurfaceMesh
from mdapy.build import build_crystal, build_porous

gold = build_crystal("fcc", 4.08, elements="Au", repeat=(40, 40, 40))  # 163 Å cube
porous = build_porous(gold, 0.3, 50.0, seed=1)  # 30 % of the atoms, waves of 50 Å
len(porous) / len(gold)  # 0.3

mesh = SurfaceMesh(radius=4.0).compute(porous)
mesh.area / porous.box.volume  # 1/Å, the surface area per volume
```

The atoms are only removed, never moved. Relax the structure, or run molecular dynamics,
before you compute properties of it.

At low solid fractions, about 0.2 and below, small parts of the solid can be cut off from
the rest. [Cluster analysis](../../analysis/clusters.md) finds them, and you keep the
largest piece:

```python
sparse = build_porous(gold, 0.15, 50.0, seed=3)
cluster = ClusterAnalysis(cutoff=3.2).compute(sparse).cluster
sparse = sparse.filter(cluster == 0)  # only the largest piece
```

## Random field and periodic surfaces

By default the field is a sum of plane waves that fit the periodic box, with wavelengths
near `wavelength` and random phases. This is Cahn's model of a spinodal structure, and the
structure has no long-range order. With `surface="gyroid"`, `"schwarz_p"` or `"schwarz_d"`
the field is instead that of a periodic minimal surface in its trigonometric approximation,
and `wavelength` is the side of its cubic cell:

```python
from mdapy.visualization import render, write_png

pictures = [
    render(porous, width=500, height=500),
    render(build_porous(gold, 0.5, 50.0, seed=1), width=500, height=500),
    render(build_porous(gold, 0.3, 80.0, surface="gyroid"), width=500, height=500),
]
write_png("images/porous.png", np.hstack(pictures))
```

![Nanoporous gold and a gyroid](images/porous.png)

*Left: nanoporous gold with a solid fraction of 0.3 from the random field. Middle: the same
field with a solid fraction of 0.5, where the solid and the pores look alike. Right: a
gyroid with a solid fraction of 0.3.*

## Parameters

`build_porous(system, solid_fraction, wavelength, *, surface="random", seed=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the solid, in a box periodic in every direction, which can be triclinic |
| `solid_fraction` | float64 | | | the fraction of the atoms that are kept, between 0 and 1 |
| `wavelength` | float64 | | Å | the wavelength of the random field, or the side of the cubic cell of a periodic surface; ligaments and pores grow with it |
| `surface` | str | `"random"` | | `"random"`, `"gyroid"`, `"schwarz_p"` or `"schwarz_d"` |
| `seed` | int64 or `numpy.random.Generator` | `None` | | the seed of the random field; the periodic surfaces are not random |

**The box.** The random field needs at least 12 wave vectors of the periodic box near the
wavelength. A box whose sides are all at least 3 wavelengths long has them. Repeat a
smaller system with [`replicate`](transform.md) first. A larger box gives a more
representative structure. A periodic surface uses a whole number of cells along each box
vector, the number nearest to the side divided by `wavelength`, and at least one.

**Molecules.** With a `molecule` column, each molecule is kept or removed as a whole,
according to the field at its center, and the number of atoms kept differs from the
requested number by at most half a molecule. A molecule must be shorter than half the box.

## Results

`build_porous` returns a `System` of the atoms that are kept, in their order, in the same
box, with their columns. The terms of a [topology](../topology.md) whose atoms are all kept
stay. Without molecules, the number of atoms is `solid_fraction` times the number of atoms
of `system`, rounded to the nearest integer.

## Errors

`build_porous` raises `InvalidParameter`

- when the box is not periodic in every direction, or the system has no atoms;
- when `solid_fraction` is not between 0 and 1;
- when `wavelength` is not more than twice the mean distance between atoms;
- when the box has too few wave vectors for the random field;
- when `surface` is not one of the four names.

## Definition

**The random field.** With the wave vectors $\mathbf k_1, \dots, \mathbf k_M$ of the
periodic box and random phases $\varphi_i$, the field at the position $\mathbf r$ is

$$
f(\mathbf r) = \sqrt{\frac{2}{M}} \sum_{i=1}^{M}
\cos(\mathbf k_i \cdot \mathbf r + \varphi_i) .
$$

The vectors are those whose length differs from $q_0 = 2\pi / \lambda$, with $\lambda$ the
`wavelength`, by at most 10 %, one of each pair $\mathbf k$ and $-\mathbf k$. When there are
more than 256, 256 of them are drawn at random. The field has the mean 0 and the variance 1
over the box, and for many waves its values have a Gaussian distribution.

**The level.** The atoms with $f(\mathbf r) < \ell$ are kept, and the level $\ell$ is chosen
so that their fraction is `solid_fraction`, $\phi$. For a Gaussian field this level is close
to $\sqrt 2\, \operatorname{erf}^{-1}(2\phi - 1)$. It is taken from the values at the atoms,
so that the fraction of atoms is exact.

**The surface area.** For a Gaussian field with wave vectors of the length $q_0$, the area
of the surface $f = \ell$ per volume is

$$
\frac{S}{V} = \frac{2 q_0}{\pi \sqrt 3} \exp\left(-\frac{\ell^2}{2}\right) ,
$$

which is about $2.3 / \lambda$ at a solid fraction of one half. The area of a surface mesh
through the centers of the outer atoms is slightly smaller.

**Periodic surfaces.** With $x$, $y$ and $z$ equal to $2\pi$ times the number of cells times
the fractional coordinates, the fields are

| `surface` | Field |
|---|---|
| `"gyroid"` | $\sin x \cos y + \sin y \cos z + \sin z \cos x$ |
| `"schwarz_p"` | $\cos x + \cos y + \cos z$ |
| `"schwarz_d"` | $\sin x \sin y \sin z + \sin x \cos y \cos z + \cos x \sin y \cos z + \cos x \cos y \sin z$ |

At a solid fraction of one half the level is 0, which is the approximate minimal surface. In
a box that is not cubic, the surface is stretched or sheared with the box.

!!! quote "Please cite"
    For the random field [Cahn (1965)](../../reference/references.md#cahn1965) and
    [Soyarslan et al. (2018)](../../reference/references.md#soyarslan2018).

## See also

- [Surface mesh](../../analysis/surface-mesh.md) measures the surface area and the volume of
  the solid, and finds the pores.
- [Polycrystals and twins](polycrystals.md) builds a solid of grains to cut the pores from.
