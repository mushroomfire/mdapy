# Elastic anisotropy of copper and titanium

The elastic constants describe completely how a crystal responds to a small load, but a 6
× 6 matrix is hard to read. This page turns the constants of copper and titanium into
numbers and pictures that answer four common questions:

- How stiff is the crystal along a given direction?
- How stiff is a polycrystal of it?
- Which shear modulus does a dislocation feel?
- Does the crystal become wider in some direction when it is stretched?

The functions and their definitions are described in [Elastic
constants](../properties/elastic-constants.md), and the figures in
[Plots](../analysis/visualization/plots.md).

!!! note "Cite the model and the data"

    The MIRAP models for 16 metals and their alloys were trained with
    [mirap](https://github.com/mushroomfire/mirap) on the data of [Song et al.
    (2024)](../reference/references.md#song2024). When you use them, cite that paper and
    MIRAP, as [mirap's README](https://github.com/mushroomfire/mirap#citation) asks.

<!-- files: high-throughput -->

Download the model [`mirap-m-unep16.txt.xz`](high-throughput/mirap-m-unep16.txt.xz) into
the working directory. It comes from the releases of
[MIRAP_models](https://github.com/mushroomfire/MIRAP_models). A faster model trained on
the same data is used in [Screening alloys in many processes](high-throughput.md).

## The constants of copper

Relax the cubic crystal at zero stress, then compute its constants:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import MIRAP
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

mirap = MIRAP("mirap-m-unep16.txt.xz")


def relaxed(structure, a, element, repeat, **options):
    crystal = build_crystal(structure, a, elements=element, repeat=repeat, **options)
    return minimize(crystal, mirap, cell="full", max_stress=1e-6).system


crystal = relaxed("fcc", 3.63, "Cu", (3, 3, 3))
copper = elastic_constants(crystal, mirap)
print(f"a = {crystal.box.matrix[0, 0] / 3:.3f} Å")
print(np.round(copper.constants, 1))
c = copper.constants
print(f"Zener ratio {2 * c[3, 3] / (c[0, 0] - c[0, 1]):.2f}")
print(f"universal anisotropy {copper.universal_anisotropy():.2f}")
```

```text
a = 3.634 Å
[[173.3 120.6 120.6   0.    0.   -0. ]
 [120.6 173.3 120.6   0.    0.   -0. ]
 [120.6 120.6 173.3   0.    0.    0. ]
 [  0.    0.   -0.   79.4  -0.    0. ]
 [  0.   -0.    0.    0.   79.4  -0. ]
 [  0.   -0.   -0.    0.    0.   79.4]]
Zener ratio 3.02
universal anisotropy 1.62
```

The rows and columns of the matrix are in the Voigt order (xx, yy, zz, yz, xz, xy). A
cubic crystal has three independent constants, $C_{11}$, $C_{12}$ and $C_{44}$. Two
numbers measure its anisotropy. The Zener ratio $2C_{44}/(C_{11} - C_{12})$ is 1 for an
isotropic crystal. For copper it is above 3, so copper is far from isotropic. The
universal anisotropy index is defined for any crystal and is zero for an isotropic one.
For copper it is 1.62.

## A polycrystal

A polycrystal with grains in every orientation is isotropic. A bulk modulus and a shear
modulus describe it, and its Young's modulus and Poisson ratio follow from them. These
moduli lie between two bounds. The Voigt bound assumes the same strain in every grain, and
the Reuss bound the same stress. The usual estimate is their mean, the Hill average:

```python
for average in ("voigt", "reuss", "hill"):
    print(
        f"{average:5s}  K {copper.bulk_modulus(average):5.1f} GPa"
        f"  G {copper.shear_modulus(average):4.1f} GPa"
        f"  E {copper.young_modulus(average=average):5.1f} GPa"
        f"  nu {copper.poisson_ratio(average=average):.3f}"
    )
```

```text
voigt  K 138.2 GPa  G 58.2 GPa  E 153.0 GPa  nu 0.315
reuss  K 138.2 GPa  G 44.0 GPa  E 119.2 GPa  nu 0.356
hill   K 138.2 GPa  G 51.1 GPa  E 136.4 GPa  nu 0.335
```

The two bounds of the bulk modulus are equal, because a cubic crystal shrinks equally in
every direction under pressure. The bounds of the shear modulus differ by almost a third,
because copper is anisotropic in shear.

## Stiff and soft directions

The Young's modulus of a single crystal depends on the direction in which it is pulled:

```python
for direction in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
    print(direction, f"{copper.young_modulus(direction):.1f} GPa")
```

```text
[1, 0, 0] 74.3 GPa
[1, 1, 0] 140.5 GPa
[1, 1, 1] 199.9 GPa
```

Copper is almost three times stiffer along ⟨111⟩ than along ⟨100⟩, and the polycrystal,
with 136 GPa, lies in between. The modulus over all directions is a surface, which is
drawn in [Elastic constants](../properties/elastic-constants.md#along-directions).
Sections of this surface in three planes are easier to read:

```python
from mdapy.visualization import plot

with plot.style():
    fig, axes = plot.figure("double", nrows=1, ncols=3)
    for ax, normal, name in zip(axes, [(0, 0, 1), (1, 1, 0), (1, 1, 1)], "abc"):
        plot.elastic_section(copper, normal=normal, ax=ax)
        ax.set_title(f"({' '.join(map(str, normal))}) plane")
        plot.panel_label(ax, name)
    fig.savefig("images/elastic-young-sections.png", dpi=200)
```

![The Young's modulus of copper in the (001), (110) and (111) planes](images/elastic-young-sections.png)

*The Young's modulus of copper for the directions in three planes. The distance of the
curve from the center is the modulus in that direction. a: the (001) plane, where the
modulus is smallest along the cube axes. b: the (110) plane, which contains ⟨100⟩, ⟨110⟩
and the stiffest direction ⟨111⟩. c: the (111) plane, where the modulus is the same in
every direction, as in every cubic crystal.*

## Shear on the slip planes

A shear modulus depends on two directions, the normal of the sheared plane and the
direction of the shear. In copper, dislocations glide on {111} planes along ⟨110⟩:

```python
slip = copper.shear_modulus(normal=[1, 1, 1], direction=[1, -1, 0])
cube = copper.shear_modulus(normal=[0, 0, 1], direction=[1, 0, 0])
soft = copper.shear_modulus(normal=[1, 1, 0], direction=[1, -1, 0])
print(f"{{111}}<110> {slip:.1f}  {{100}}<010> {cube:.1f}  {{110}}<1-10> {soft:.1f} GPa")
```

```text
{111}<110> 33.9  {100}<010> 79.4  {110}<1-10> 26.3 GPa
```

The modulus for shear on the cube faces is $C_{44}$, and that for shear on {110} along
⟨1-10⟩ is $(C_{11} - C_{12})/2$. The modulus of the slip systems is 33.9 GPa, much smaller
than the 51.1 GPa of the polycrystal. On a (111) plane, it is the same for every direction
of shear.

On most other planes, the shear modulus lies between a smallest and a largest value,
depending on the direction of shear. `elastic_surface` draws either of them for every
normal $\mathbf n$ of the plane:

```python
with plot.style():
    fig, (left, right) = plot.figure(
        "double", nrows=1, ncols=2, subplot_kw={"projection": "3d"}
    )
    plot.elastic_surface(copper, "shear_modulus", ax=left, extreme="min")
    plot.elastic_surface(copper, "shear_modulus", ax=right, extreme="max")
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    fig.savefig("images/elastic-shear.png", dpi=200)
```

![The smallest and the largest shear modulus of copper](images/elastic-shear.png)

*The shear modulus of copper on the plane normal to each direction. a: the smallest over
the directions of shear. b: the largest. For planes normal to ⟨100⟩, both are $C_{44}$.
For planes normal to ⟨111⟩, they are also equal, because the modulus is the same in every
direction of shear.*

## A stretch that makes copper wider

The Poisson ratio also depends on two directions, that of the stretch and that of the
contraction across it. When copper is stretched along [110], it contracts strongly along
[001] and expands along [1-10]:

```python
print(f"{copper.poisson_ratio([1, 1, 0], [0, 0, 1]):.3f}")
print(f"{copper.poisson_ratio([1, 1, 0], [1, -1, 0]):.3f}")
print(f"{copper.poisson_ratio([1, 0, 0], [0, 1, 0]):.3f}")
```

```text
0.776
-0.115
0.410
```

A negative Poisson ratio in some direction is common among cubic metals ([Baughman et al.
(1998)](../reference/references.md#baughman1998)). When copper is stretched along a cube
axis, the ratio is 0.410 in every direction across it. The next figure shows the largest
and the smallest ratio for all stretches in the cube face. The smallest ratio is negative
around ⟨110⟩, where its curve is dashed:

```python
with plot.style():
    fig, ax = plot.figure()
    plot.elastic_section(copper, "poisson_ratio", ax=ax, extreme="max", label="largest")
    plot.elastic_section(
        copper, "poisson_ratio", ax=ax, extreme="min", label="smallest"
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    fig.savefig("images/elastic-poisson.png", dpi=200)
```

![The largest and the smallest Poisson ratio of copper for stretches in the cube face](images/elastic-poisson.png)

*The largest and the smallest Poisson ratio of copper over the directions across the
stretch, for each direction of stretch in the (001) plane. The distance of the curve from
the center is the size of the ratio. The curve is dashed where the ratio is negative.*

## Titanium

Hexagonal titanium has five independent constants. In the box that `build_crystal` makes,
its c axis is along z:

```python
crystal = relaxed("hcp", 2.94, "Ti", (4, 4, 3), c=4.65)
titanium = elastic_constants(crystal, mirap)
print(np.round(titanium.constants, 1))
print(np.round(titanium.young_modulus([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), 1))
print(np.round(titanium.linear_compressibility([[1, 0, 0], [0, 0, 1]]), 5))
```

```text
[[170.9  85.3  69.7   0.    0.    0. ]
 [ 85.3 170.9  69.7   0.    0.    0. ]
 [ 69.7  69.7 198.7   0.    0.    0. ]
 [ -0.    0.    0.   53.8   0.   -0. ]
 [  0.   -0.   -0.   -0.   53.8   0. ]
 [  0.    0.   -0.    0.    0.   42.8]]
[121.2 121.2 160.8]
[0.00313 0.00283]
```

$C_{66}$ is $(C_{11} - C_{12})/2$, and all directions in the basal plane are equivalent.
The Young's modulus is 121.2 GPa along x, along y, and along any direction between them.
Along the c axis it is 160.8 GPa. Under pressure, the crystal shrinks about 10 % less
along c than across it. A plane that contains the c axis shows both:

```python
with plot.style():
    fig, (left, right) = plot.figure("double", nrows=1, ncols=2)
    plot.elastic_section(titanium, normal=(0, -1, 0), ax=left)
    plot.elastic_section(titanium, "linear_compressibility", (0, -1, 0), ax=right)
    plot.panel_label(left, "a")
    plot.panel_label(right, "b")
    fig.savefig("images/elastic-titanium.png", dpi=200)
```

![The Young's modulus and the linear compressibility of titanium in a plane through its c axis](images/elastic-titanium.png)

*Titanium in the directions of the x-z plane, with the c axis upward. a: the Young's
modulus. b: the linear compressibility.*

## A crystal in other axes

The constants, and every direction that you give to these functions, refer to the axes of
the box. The following code builds copper with [1-10], [11-2] and [111] along x, y and z.
Its matrix of constants changes, because the crystal is turned, but its physical
properties do not:

```python
turned = elastic_constants(
    relaxed(
        "fcc", 3.63, "Cu", (2, 1, 1), orientation=[(1, -1, 0), (1, 1, -2), (1, 1, 1)]
    ),
    mirap,
)
print(np.round(turned.constants, 1))
print(f"{turned.young_modulus([0, 0, 1]):.1f} GPa along z")
print(f"universal anisotropy {turned.universal_anisotropy():.2f}")
```

```text
[[226.4 102.9  85.3 -25.   -0.    0. ]
 [102.9 226.4  85.3  25.    0.   -0. ]
 [ 85.3  85.3 244.1   0.   -0.    0. ]
 [-25.   25.   -0.   44.    0.   -0. ]
 [ -0.   -0.   -0.    0.   44.  -25. ]
 [  0.    0.    0.   -0.  -25.   61.7]]
199.9 GPa along z
universal anisotropy 1.62
```

The z axis is now along [111], and the Young's modulus along it is the one found for ⟨111⟩
above. The anisotropy index is also the same, because it is a property of the crystal and
does not depend on the axes.

## See also

- [Elastic constants](../properties/elastic-constants.md).
- [MIRAP](../simulation/potentials/mirap.md) and [Energy
  minimization](../simulation/minimize.md).
- [Plots](../analysis/visualization/plots.md).

Next: [Lattice dynamics of solid argon](argon.md).
