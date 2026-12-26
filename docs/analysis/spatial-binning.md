# Spatial binning

Spatial binning shows how a property varies in space, for example across an interface or
below a surface. `SpatialBinning` divides the box into bins of equal size along one, two
or three of its vectors, and reduces a property of the atoms in each bin to one value,
such as the mean, the sum, the sum per volume, the minimum or the maximum. One vector
results in a profile, two in a map over a plane, and three in a grid.

The example is a copper crystal whose upper half is disordered like a liquid. It computes
a profile and a map of the solid-like atoms:

```python
import numpy as np
from mdapy.analysis import SpatialBinning, SteinhardtParameters
from mdapy.build import build_crystal

# copper whose upper half is disordered like a liquid
rng = np.random.default_rng(0)
melt = build_crystal("fcc", 3.615, elements="Cu", repeat=(8, 8, 12))
shaking = np.where(melt["positions.z"] > 22.0, 0.6, 0.1)[:, None]
melt = melt.with_columns(
    positions=melt["positions"] + rng.normal(0, shaking, (len(melt), 3))
)
melt = melt.with_columns(SteinhardtParameters(solid=True).compute(melt))

# the fraction of solid-like atoms in 24 slabs along z
profile = SpatialBinning("solid", 24, axes="z").compute(melt)
profile.centers[0]  # Å along c, the middle of each slab
profile.values  # 1 in the crystal, near 0 above 22 Å
profile.counts  # atoms in each slab

# a map over x and z of the mean number of solid-like bonds
bonds = SpatialBinning("solid_bonds", (16, 24), axes=("x", "z")).compute(melt)
bonds.values.shape  # (16, 24)

# the solid-like atoms per Å³ in each slab
density = SpatialBinning("solid", 24, reduction="density").compute(melt)
```

```python
from mdapy.visualization import plot

with plot.style():
    fig, (left, right) = plot.figure("double", 60, ncols=2)
    left.plot(profile.centers[0], profile.values, marker="o", markersize=3)
    left.set_xlabel("z (Å)")
    left.set_ylabel("Fraction of solid-like atoms")
    image = right.imshow(
        bonds.values.T,
        origin="lower",
        extent=(0, melt.box.matrix[0, 0], 0, melt.box.matrix[2, 2]),
        aspect="auto",
        vmin=0,
        vmax=12,
    )
    right.set_xlabel("x (Å)")
    right.set_ylabel("z (Å)")
    fig.colorbar(image, ax=right, label="Solid-like bonds")
    plot.save(fig, "images/spatial-binning", formats=("png",))
```

![A profile and a map of solid-like atoms](images/spatial-binning.png)

*Solid-like atoms in half-disordered copper. Left: their fraction decreases from 1 to 0
across the interface at 22 Å. It increases again at the top, because the crystal below the
periodic boundary orders the first layer. Right: the mean number of solid-like bonds over
x and z.*

## Moving atoms

In a shock, a flyer or a flow, the atoms of a slab move together. If you compute a
temperature from their velocities directly, this common motion counts as heat. Three
reductions avoid this:

- `"mass_mean"` of a column of velocities is the velocity of the center of mass of each
  bin.
- `"temperature"` of a column of velocities first subtracts this velocity.
- `"stress"` of a column of atomic virials does the same for its kinetic part.

The example is copper at 300 K whose upper half moves down at 1 km/s:

```python
import numpy as np
from mdapy import units
from mdapy.analysis import SpatialBinning
from mdapy.build import build_crystal
from mdapy.calculators import EAM

copper = EAM.zhou(["Cu"])
crystal = build_crystal("fcc", 3.615, elements="Cu", repeat=(6, 6, 24))
# velocities of 300 K, and the upper half moving down at 10 Å/ps, 1 km/s
mass = 63.546 * units.AMU_A2_PER_PS2_TO_EV  # eV ps²/Å²
sigma = np.sqrt(units.BOLTZMANN * 300.0 / mass)
v = np.random.default_rng(1).normal(0.0, sigma, (len(crystal), 3))
upper = crystal["positions.z"] > crystal.box.matrix[2, 2] / 2 - 0.5  # 12 slabs of 24
v[upper, 2] -= 10.0
moving = crystal.with_columns(velocities=v)
moving = copper.compute(moving, ("atomic_virials",)).attach(moving)

velocity = SpatialBinning("velocities", 24, reduction="mass_mean").compute(moving)
temperature = SpatialBinning("velocities", 24, reduction="temperature").compute(moving)
stress = SpatialBinning("atomic_virials", 24, reduction="stress").compute(moving)
# the kinetic energy of each slab with the motion, as a temperature
hot = moving.with_columns(kinetic=mass * (v * v).sum(axis=1) / (3 * units.BOLTZMANN))
naive = SpatialBinning("kinetic", 24).compute(hot)
temperature.values  # about 300 K in every slab
stress.values[:, 2, 2]  # GPa, about -0.35 in both halves: the motion is no stress
```

```python
from mdapy.visualization import plot

z = temperature.centers[0] / 10  # nm
with plot.style():
    fig, (a, b) = plot.figure("double", 60, ncols=2)
    a.plot(z, velocity.values[:, 2], marker="o", markersize=3)
    a.set(xlabel="z (nm)", ylabel="Velocity of the slab along z (Å/ps)")
    b.plot(z, naive.values, marker="o", markersize=3, label="with the motion")
    b.plot(
        z,
        temperature.values,
        marker="o",
        markersize=3,
        label="about the center of mass",
    )
    b.set(xlabel="z (nm)", ylabel="Temperature (K)", yscale="log")
    b.legend()
    for ax, label in zip((a, b), "ab"):
        plot.panel_label(ax, label)
    plot.save(fig, "images/spatial-binning-moving", formats=("png",))
```

![The velocity and the temperature of the slabs of copper whose upper half moves](images/spatial-binning-moving.png)

*Slabs of copper whose upper half moves. a: The velocity of the center of mass of each
slab is zero in the lower half, and 10 Å/ps downward in the upper half. b: The total
kinetic energy of the slabs corresponds to about 2900 K in the moving half. Relative to
the center of mass of each slab, both halves are at 300 K.*

The virials of the atoms come from a calculator, with
`potential.compute(system, ("atomic_virials",)).attach(system)`. The velocities come from
the system. If the atoms of one slab have several common velocities, as in a slab across a
shock front, their spread remains in the temperature.

## Fixed bins

By default the bins divide the box, so they change when the box changes. In [molecular
dynamics](../simulation/running.md#parameters) the box grows along a direction that is not
periodic when atoms leave it, for example when a shock reaches a free surface and the
crystal releases or spalls. The bins of each frame then differ.

`bounds` fixes the range of each axis instead, so that every frame has the same bins,
wherever the box is. The range is in Å from (0, 0, 0) along the box vector. For a box
vector along x, y or z it is the coordinate itself. Atoms outside the range are not
included. The example uses slabs of 4 Å from z = −20 to 120 Å, which is more than the
height of 87 Å of the copper above:

```python
fixed = SpatialBinning(
    "velocities", 35, reduction="temperature", bounds=[(-20.0, 120.0)]
).compute(moving)
fixed.centers[0][:3]  # -18, -14, -10 Å
fixed.counts[:5]  # no atoms below the copper
```

## Parameters

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `column` | str | | | a column, a component such as `positions.z`, or an expression over the columns, as in `system[...]` |
| `bins` | int32 or sequence of int32 | | | the number of bins along each axis, or one number for all axes |
| `axes` | int32, str or a sequence of them | `"z"` | | the box vectors along which to divide the box: one to three of 0, 1, 2 or x, y, z |
| `reduction` | str | `"mean"` | | one of `REDUCTIONS`, listed below |
| `bounds` | sequence of (float64, float64) or `None` | `None` | Å | the range (lo, hi) of each axis along its box vector from (0, 0, 0), or `None` for the box, as described in [Fixed bins](#fixed-bins) |

| Reduction | Value of a bin |
|---|---|
| `"mean"`, `"sum"`, `"min"`, `"max"` | the mean, sum, minimum or maximum |
| `"density"` | the sum per Å³ |
| `"mass_mean"` | the mean weighted by the masses |
| `"temperature"` | the temperature of the velocities relative to the center of mass of the bin, in K |
| `"stress"` | the stress from the virials of the atoms and their velocities relative to the center of mass of the bin, in GPa, positive under tension |

`compute(system)` takes the system. Along periodic vectors the atoms are first wrapped
into the box. Along the other vectors, atoms outside the box are not included. With
`bounds`, atoms outside the range of an axis are not included either.

## Results

`compute` returns a `SpatialBinningResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `values` | (n1[, n2[, n3]]) float64 | the reduced property in each bin. A property with several components adds a last axis, and a stress adds two, (3, 3). The mean, minimum and maximum of an empty bin are NaN, and so is the temperature of a bin with fewer than two atoms |
| `counts` | (n1[, n2[, n3]]) int64 | the number of atoms in each bin |
| `centers` | tuple of (n,) float64 | for each axis, the centers of its bins in Å along its box vector, measured from the origin of the box, or with `bounds` from (0, 0, 0) |

The axes of the arrays are in the order in which you gave them: `values[i, j]` belongs to
bin `i` along the first axis and bin `j` along the second.

## Errors

The constructor raises `InvalidParameter`

- when there is no axis, or more than three;
- when an axis is unknown or repeated;
- when a number of bins is not a positive integer, or the numbers do not match the axes;
- when the reduction is unknown;
- when `bounds` does not contain, for each axis, `None` or two finite numbers with lo
  below hi.

`compute` raises `InvalidParameter`

- when the system does not have the property;
- when the column for a temperature is not (N, 3);
- when the column for a stress is not (N, 3, 3).

It raises `MissingProperty` when `"mass_mean"`, `"temperature"` or `"stress"` is used and
the system has neither a `mass` nor an `element` column, and when `"stress"` is used
without velocities.

## Definition

**Bins.** The bin of an atom along a box vector is $\lfloor n s \rfloor$. Here $s$ is the
fractional coordinate of the atom along that vector, from 0 to below 1, and $n$ is the
number of bins along it.

**Density.** It is the sum divided by the volume of a bin, $V / (n_1 n_2 n_3)$. Here $V$
is the volume of the box, and $n_1$, $n_2$ and $n_3$ are the numbers of bins along its
three vectors, which are 1 along a vector that is not divided. With `bounds`, this volume
is multiplied by the fraction of each box vector that its range covers.

**Temperature and stress.** A bin has $N$ atoms with masses $m_i$ and velocities
$\mathbf v_i$. Its center of mass has the velocity
$\bar{\mathbf v} = \sum_i m_i \mathbf v_i / \sum_i m_i$, and

$$
T = \frac{\sum_i m_i |\mathbf v_i - \bar{\mathbf v}|^2}{3 (N - 1) k_B}, \qquad
\boldsymbol\sigma = -\frac{1}{V_\mathrm{bin}} \sum_i \left[ \mathsf W_i + m_i
(\mathbf v_i - \bar{\mathbf v}) \otimes (\mathbf v_i - \bar{\mathbf v}) \right],
$$

where $k_B$ is the Boltzmann constant, $\mathsf W_i$ is the virial of atom $i$, positive
under compression, and $V_\mathrm{bin}$ is the volume of the bin. The temperature contains
$N - 1$ instead of $N$, because the velocity of the center of mass takes three of the $3N$
degrees of freedom.

## See also

- OVITO has the same analysis as [Spatial
  binning](https://docs.ovito.org/reference/pipelines/modifiers/spatial_binning.html). For
  the mean, minimum and maximum of an empty bin it returns 0, and `SpatialBinning` returns
  NaN, because an empty bin has no value.
