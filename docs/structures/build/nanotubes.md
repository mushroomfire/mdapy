# Nanotubes

`build_nanotube` rolls a honeycomb layer, such as graphene or boron nitride, into a
single-walled tube. You choose the tube by its chiral indices $(n, m)$, which give the
circumference as $\mathbf C = n\mathbf a_1 + m\mathbf a_2$ in the lattice vectors of the
layer. Tubes with $m = n$ are called armchair, with $m = 0$ zigzag, and all others chiral.

```python
from mdapy.build import build_nanotube

tube = build_nanotube(10, 10, repeat=5)  # armchair, carbon, 200 atoms
zigzag = build_nanotube(9, 0, repeat=3)
chiral = build_nanotube(6, 3)  # one period: 84 atoms, 11.3 Å long
boron_nitride = build_nanotube(8, 8, bond=1.446, elements=("B", "N"), repeat=5)
```

The tube is periodic along z with its exact translation period, and `repeat` sets the
number of periods. Its axis is the z axis through $x = y = 0$. Across the axis the box is
not periodic and is `vacuum` wider than the tube.

The atoms are where the geometry puts them, without relaxation. In particular, the bonds
of a thin tube are a little shorter than in the flat layer. [Relax](../../simulation/minimize.md)
the tube with a potential before you use its energy or start a simulation.

## Multi-walled tubes

All tubes share the same axis, so [`combine`](combine.md) puts one inside another. The
walls need the same period along z, which holds for two armchair or two zigzag tubes. The
first tube provides the box, so name the outermost one first:

```python
from mdapy.transform import combine

double = combine(build_nanotube(10, 10, repeat=5), build_nanotube(5, 5, repeat=5))
```

Here the radii differ by 3.39 Å, about the distance between the layers of graphite.

This draws the three kinds of tube and the double-walled one:

```python
import numpy as np
from mdapy.transform import create_bonds
from mdapy.visualization import render, write_png

options = dict(
    bonds="topology", representation="ball_and_stick", box=False, width=380, height=380
)
pictures = [
    render(create_bonds(t, 1.6), view=(-0.9, 0.5, -0.35), **options)
    for t in (
        build_nanotube(8, 8, repeat=5),
        build_nanotube(14, 0, repeat=3),
        build_nanotube(10, 5),
    )
]
pictures.append(render(create_bonds(double, 1.6), view="top", **options))
write_png("images/nanotubes.png", np.hstack(pictures))
```

![Four carbon nanotubes](images/nanotubes.png)

*Carbon nanotubes. From left to right: armchair (8, 8), zigzag (14, 0), chiral (10, 5),
and the double-walled (5, 5) in (10, 10) seen along its axis.*

## Parameters

`mdapy.build.build_nanotube(n, m, *, bond=1.42, elements="C", repeat=1, vacuum=10.0)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `n`, `m` | int32 | | | the chiral indices, not negative and not both 0. $(m, n)$ is the mirror image of $(n, m)$ |
| `bond` | float64 | 1.42 | Å | the bond length of the flat layer; 1.42 is graphene, about 1.446 boron nitride |
| `elements` | str or sequence of 2 str | `"C"` | | one element, or one for each of the two sublattices |
| `repeat` | int32 | 1 | | the number of periods along z |
| `vacuum` | float64 | 10 | Å | how much wider the box is than the tube, along x and y |

## Results

The result is a `System` with the columns `positions` and `element`, ordered by z. With
$d_R$ the greatest common divisor of $2n + m$ and $2m + n$, a tube has

| Quantity | Value |
|---|---|
| atoms in one period | $4(n^2 + nm + m^2)/d_R$ |
| diameter | $\lvert\mathbf C\rvert/\pi$, with $\lvert\mathbf C\rvert = \sqrt{3(n^2 + nm + m^2)}$ times the bond length |
| period along z | $\sqrt 3\,\lvert\mathbf C\rvert/d_R$ |

Every atom has three neighbors. Chiral tubes with large $n$ and $m$ and $d_R = 1$ have
long periods and many atoms.

## Errors

`build_nanotube` raises
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter) when
`n` or `m` is not an integer of at least 0 or both are 0, `bond` is not positive, `vacuum`
is negative, `repeat` is below 1, or `elements` is not one or two known elements.

## See also

- [Bending and twisting](bending.md) rolls any sheet and twists tubes and wires.
