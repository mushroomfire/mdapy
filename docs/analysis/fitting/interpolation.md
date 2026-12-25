# Interpolation

Interpolation computes values between the points at which you know a quantity, for example
the energy between the lattice constants of a few DFT calculations. A cubic spline is a
smooth curve through every known value, with continuous first and second derivatives. It
also yields slopes, curvatures and integrals.

In `mdapy.fitting`, `Spline` interpolates values at points on a line, and `GridSpline`
values on a rectangular grid. The example interpolates the energy of copper between eight
lattice constants:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.fitting import Spline

# the energy per atom of copper at eight lattice constants
potential = EAM.zhou(["Cu"])
a = np.linspace(3.45, 3.80, 8)
energy = np.array(
    [
        potential.compute(build_crystal("fcc", s, elements="Cu"), ("energy",)).energy
        / 4
        for s in a
    ]
)

curve = Spline(a, energy)
fine = np.linspace(3.45, 3.80, 3501)
best = fine[np.argmin(curve(fine))]  # Å, 3.615
curve(best)  # eV, -3.540
curve(best, 2)  # eV/Å², 7.09: the curvature at the minimum
curve.integral(3.5, 3.7)  # eV Å
curve(3.9)  # NaN: no values beyond the points
```

A `Spline` can contain several curves through the same points. Give them as the columns of
`y`. The values of the spline then have one more axis.

## Parameters

`Spline(x, y, *, boundary="not-a-knot", slopes=None, extrapolate=False)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x` | (n,) float64 | | the points, strictly increasing, two or more |
| `y` | (n,) or (n, m) float64 | | the values at the points, or those of m curves |
| `boundary` | str | `"not-a-knot"` | the condition at the two ends, one of `BOUNDARIES`: `"not-a-knot"` makes the third derivative continuous at the second and the second-last point; `"natural"` makes the second derivatives zero; `"clamped"` uses the first derivatives in `slopes`; `"periodic"` makes a periodic curve, whose first and last values must be equal |
| `slopes` | (2,) or (2, m) float64 | `None` | the first derivatives at the two ends, only for `"clamped"` |
| `extrapolate` | bool | `False` | continue the first and the last cubic beyond the points. Otherwise the values there are NaN, or for `"periodic"` those of the repeated curve |

`GridSpline(x, y, z, *, boundary="not-a-knot", extrapolate=False)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `x`, `y` | (nx,) and (ny,) float64 | | the points along the two axes, each strictly increasing, two or more |
| `z` | (nx, ny) float64 | | the values on the grid |
| `boundary` | str or (str, str) | `"not-a-knot"` | the condition for both axes, or one for each, as for `Spline` but without `"clamped"`; `"periodic"` is for a surface that repeats with the grid |
| `extrapolate` | bool | `False` | as for `Spline` |

With `"not-a-knot"`, four points result in a single cubic, three in a parabola, and two in
a straight line.

## Results

| Method or attribute | Returns |
|---|---|
| `Spline(at, derivative=0)` | the float64 values at the points `at`, or their derivative of order 1 to 3. The result has the shape of `at`, followed by (m,) for m curves |
| `Spline.integral(start, end)` | the integral from start to end, a float64, or (m,) float64 for m curves |
| `GridSpline(x, y, *, dx=0, dy=0)` | the float64 values or derivatives at the points, where x and y are broadcast together |
| `x`, `y`, `boundary` | the points, the values and the conditions that you gave |

## A periodic surface

Some surfaces repeat with a cell, such as the energy of a crystal against the shift of one
half over the other. A coarse periodic grid of values is then enough for the whole
surface:

```python
from mdapy.fitting import GridSpline
from mdapy.visualization import plot

# an energy on the shifts of a square cell: a 9 by 9 grid, its last row and
# column equal to its first
x = y = np.linspace(0.0, 1.0, 9)
z = np.cos(2 * np.pi * x)[:, None] ** 2 + 0.5 * np.sin(2 * np.pi * y)[None, :] ** 2
surface = GridSpline(x, y, z, boundary="periodic")
fine = np.linspace(0.0, 2.0, 201)  # two cells
fx, fy = np.meshgrid(fine, fine, indexing="ij")
with plot.style():
    fig, (left, right) = plot.figure("double", 70, ncols=2)
    left.pcolormesh(x, y, z.T, shading="nearest")
    left.set_title("9 × 9 values")
    right.pcolormesh(fine, fine, surface(fx, fy).T, shading="gouraud")
    right.set_title("the periodic spline, two cells")
    for ax in (left, right):
        ax.set_aspect("equal")
        ax.set_xlabel("shift along x")
    left.set_ylabel("shift along y")
    plot.save(fig, "images/interpolation", formats=("png",))
```

![A coarse periodic grid and the spline through it](images/interpolation.png)

*An energy as a function of the shift of a square cell. Left: the 9 × 9 values. Right: the
periodic spline through them, over two cells.*

## Errors

The splines raise
[`InvalidParameter`](../../reference/api/utilities.md#mdapy.errors.InvalidParameter)

- when points are not strictly increasing or not finite;
- when the values have the wrong shape;
- when the boundary is unknown;
- when `slopes` are missing for `"clamped"`, are given for another boundary, or have the
  wrong shape;
- when the first and the last value of a periodic spline differ;
- when the order of a derivative is out of range;
- when a limit of an integral is beyond the points and the spline does not extrapolate.

## Definition

On each interval between neighboring points the spline is a cubic polynomial. At every
point, the two adjacent cubics have equal values and equal first and second derivatives.
This leaves two free conditions, which `boundary` sets.

A `GridSpline` is the spline along x of the splines along y. It passes through the values
at the points of the grid. Along any line of the grid it equals the `Spline` through the
values on that line.

## See also

- [Curve fitting](curve-fitting.md) passes near noisy values instead of through them.
