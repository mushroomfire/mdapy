# Peierls–Nabarro model

How wide is the core of a dislocation, and how easily does it move? The Peierls–Nabarro
model answers this without a simulation of the dislocation itself. `peierls_nabarro` needs
two inputs from small calculations: the [energy of every slip](defect-energies.md) in the
glide plane, and the elastic constants. It gives the width of the core, or the distance
between its partials, and the order of magnitude of the stress that moves the dislocation.

!!! warning "The Peierls stress is only an order of magnitude"
    Use the Peierls energy and stress to compare materials, or edge and screw dislocations,
    but not as numbers to rely on. They fall exponentially with the width of the core, and
    they depend on how the elastic energy is made discrete (see
    [below](#how-far-the-peierls-stress-goes)). The disregistry and the width hardly depend
    on it. For a reliable stress, move the dislocation [in a crystal of
    atoms](../examples/peierls-stress.md).

```python
import numpy as np
import mdapy as mp
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import gamma_surface, peierls_nabarro

a, elastic = 3.5197, (243.9, 145.8, 123.9)  # nickel: Å and GPa, of the potential below
axes = [(1, -1, 0), (1, 1, -2), (1, 1, 1)]
crystal = build_crystal("fcc", a, elements="Ni", orientation=axes, repeat=(1, 1, 4))
crystal = crystal.with_box(mp.Box(crystal.box.matrix, pbc=(True, True, False)))
surface = gamma_surface(crystal, EAM.zhou(["Ni"]), (12, 18))

# x is along [1-10], y along [11-2] and z along [111]
burgers = [a / np.sqrt(2), 0, 0]
edge = peierls_nabarro(
    surface, burgers, [0, 1, 0], elastic, a / np.sqrt(8), orientation=axes
)
screw = peierls_nabarro(
    surface, burgers, [1, 0, 0], elastic, a * np.sqrt(6) / 4, orientation=axes
)
edge.width, screw.width  # Å, about 25.1 and 11.3: the distances between the partials
screw.peierls_stress  # GPa, some MPa
```

The next example compares the slip across the plane, the disregistry, with that of relaxed
atoms. It also draws the stress on the way to the next row of atoms:

```python
from mdapy.analysis import disregistry
from mdapy.build import dislocation_cylinder
from mdapy.simulation import minimize
from mdapy.visualization import plot

options = {"elements": "Ni", "dissociation": edge.width}
core = dislocation_cylinder("fcc edge", a, elastic, 50.0, **options)
perfect = dislocation_cylinder("fcc edge", a, elastic, 50.0, **options, displaced=False)
core = minimize(core, EAM.zhou(["Ni"]), max_force=1e-3).system
atoms = disregistry(core, perfect, [-a / np.sqrt(2), 0, 0])
atoms.width  # Å, about 25

with plot.style():
    fig, axs = plot.figure("double", ncols=2)
    plot.disregistry(edge, ax=axs[0], marker="", label="model")
    middle = np.interp(0.5, atoms.disregistry @ atoms.burgers / (a**2 / 2), atoms.x)
    part = atoms.disregistry @ atoms.burgers / (a**2 / 2)
    axs[0].plot(atoms.x - middle, part, "o", ms=2, label="atoms")
    axs[0].set(xlim=(-45, 45))
    axs[0].legend()
    axs[1].plot(screw.position, 1000 * screw.stress)
    axs[1].set(xlabel="position (Å)", ylabel="stress (MPa)")
    plot.save(fig, "images/peierls-nabarro", formats=("png",))
```

![The Peierls-Nabarro model of dislocations in nickel](images/peierls-nabarro.png)

*Left: the slip across the glide plane of the edge dislocation in nickel, divided by the
Burgers vector, in the model and between relaxed atoms with the same potential. Right: the
stress that holds the screw dislocation at each position between one row of atoms and the
next. The largest value is the Peierls stress.*

## Parameters

`peierls_nabarro(fault, burgers, line, elastic, spacing, *, orientation=None, axis="z", peierls=True)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `fault` | `GammaSurfaceResult` or `StackingFaultResult` | | | the energy of slip: the gamma surface of the plane, or the curve of `stacking_fault_energy` along the Burgers vector over a whole period. The curve allows no slip to the side, so the model then finds no partials that need it, such as those of fcc |
| `burgers` | (3,) float64 | | Å | the Burgers vector in the Cartesian axes of the crystal of `fault`. It must be a period of `fault` |
| `line` | (3,) float64 | | | the direction of the dislocation line in the plane, in the same axes and of any length |
| `elastic` | array_like of float64 | | GPa | (C11, C12, C44) of a cubic crystal, or the (6, 6) Voigt matrix of any crystal |
| `spacing` | float64 | | Å | the distance between neighboring rows of atoms parallel to the line, within one plane of atoms |
| `orientation` | (3, 3) | the same axes | | the directions along x, y and z of the crystal of `fault`, written in the axes of `elastic` |
| `axis` | int32 or str | `"z"` | | the Cartesian axis normal to the plane, as for `fault` |
| `peierls` | bool | `True` | | whether to move the dislocation to the next row, which gives the Peierls energy and stress. `False` computes only the core and is faster |

To get `spacing`, divide the area per atom in the plane by the period along the line:

| Plane and Burgers vector | Edge | Screw | 60° |
|---|---|---|---|
| fcc and diamond {111}, a/2⟨110⟩ | a/√8 | a√6/4 | a√6/4 |
| bcc {110}, a/2⟨111⟩ | a√3/6 | a√6/3 | |
| hcp (0001), a/3⟨11-20⟩ | a/2 | a√3/2 | a√3/2 |

In diamond, the glide plane can lie between two planes that are far apart (the shuffle set)
or close together (the glide set). You choose with the `height` of `gamma_surface`.

## Results

The function returns a `PeierlsNabarroResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `x` | (M,) float64 | the positions of the rows of atoms across the line in Å, along the cross product of the normal and `line`. The center of the core is at 0 |
| `disregistry` | (M, 3) float64 | the displacement of the upper plane relative to the lower one in Å, from 0 to the Burgers vector |
| `burgers` | (3,) float64 | the Burgers vector, as given |
| `width` | float64 | the distance in Å between the places where a quarter and three quarters of the Burgers vector are reached. For a compact core this is twice the half-width, for a split core the distance between the partials |
| `misfit_energy` | float64 | the energy of the misfit across the plane in eV/Å |
| `position` | (Q,) float64 or None | the positions of the center on the way to the next row in Å, from 0 to `spacing` |
| `stress` | (Q,) float64 or None | the shear stress in GPa along the Burgers vector that holds the dislocation at each position |
| `peierls_energy` | float64 or None | the energy barrier to the next row without stress in eV/Å; only an order of magnitude |
| `peierls_stress` | float64 or None | the largest absolute value of `stress` in GPa; only an order of magnitude |

[`plot.disregistry`](../analysis/visualization/plots.md) draws the core, and also that of
[atoms](../analysis/dislocation-cores.md).

How good are the widths? The table compares the distance between the partials in Å, computed
in three ways with the potentials of Zhou et al.: with this model, from the elastic forces
between two partial lines, and from relaxed atoms with the [dislocation
analysis](../analysis/dislocations.md).

| Dislocation | Model | Elasticity | Atoms |
|---|---|---|---|
| Al edge | 51.6 | 45.8 | 46.0 |
| Al screw | 24.7 | 17.9 | 21.1 |
| Ni edge | 25.1 | 23.9 | 25.3 |
| Ni screw | 11.3 | 9.2 | 12.9 |

In silicon, with the potential of Stillinger and Weber, the dislocations of the shuffle set
stay compact. The screw dislocation is 2.4 Å wide and has a Peierls stress of 2.4 GPa. The
60° dislocation is 4.8 Å wide, with 1.4 GPa.

## How far the Peierls stress goes

The dislocation feels a resistance because the atoms sit in discrete rows. The model does
not say how the elastic energy between two rows should be computed, and every choice gives
another Peierls stress. In the table, the first three columns of stresses show three
choices. The last column is another approach, the sum of the misfit energy over the rows of
a rigid core. The table uses a sinusoidal energy of slip, rows one Burgers vector apart, and
a half-width $\zeta$ that the continuous model would give. The stresses are divided by $K$,
which is defined below:

| ζ / spacing | This function | \|sin\| | cut at the zone edge | Joós and Duesbery |
|---|---|---|---|---|
| 0.5 | 0.046 | 0.027 | 0.019 | 0.044 |
| 0.75 | 0.014 | 0.0060 | 0.0036 | 0.0090 |
| 1 | 4.2e-3 | 1.3e-3 | 7.2e-4 | 1.9e-3 |
| 1.5 | 2.8e-4 | 5.8e-5 | 2.9e-5 | 8.1e-5 |
| 2 | 1.5e-5 | 2.6e-6 | 1.2e-6 | 3.5e-6 |

- **This function** lets the disregistry grow linearly from one row to the next, as Bulatov
  and Kaxiras do.
- **`|sin|`** uses the energy of a wave of wave number $k$ in a row of springs.
- **Cut at the zone edge** keeps the $|k|$ of the continuous model up to the shortest wave
  that the rows allow.
- **Joós and Duesbery** take the core of the continuous model, move it rigidly, and sum the
  misfit energy over the rows.

For wide cores the first three give the same elastic energy. Still, at a half-width of two
rows their stresses differ by up to an order of magnitude.

A split core is even more sensitive, because its two partials do not pass the rows at the
same time. For the screw dislocation in nickel, the stress varied between 2 and 8 MPa when
the gamma surface had between 12 × 18 and 24 × 36 points, while the width changed by only
0.1 Å. A stress below a few MPa only tells you that the dislocation moves easily.

The model describes only cores that spread in one plane. The screw dislocation of bcc metals
is different: its core spreads over three planes, so it has to be studied [with
atoms](../examples/peierls-stress.md).

## Errors

`peierls_nabarro` raises `InvalidParameter` when

- the Burgers vector or the line is not in the plane, or the Burgers vector is not a period
  of `fault`;
- the Burgers vector is not along the curve of a `StackingFaultResult`, or this curve does
  not cover a whole period;
- `spacing` is not positive, or `orientation` is not orthogonal;
- the stacking fault has no positive energy, so that the partials would move apart without
  end. Potentials of short range give such faults. An example is the glide set of silicon
  with the potential of Stillinger and Weber, whose fault has no energy at all;
- the core would need more than 2000 rows, because the energy of slip is very low or
  `spacing` is far too small;
- the core is not found;
- the way to the next row is not found. `peierls=False` then still gives the core.

## Definition

The disregistry $\boldsymbol\delta(x)$ is the displacement of the crystal above the plane
relative to that below. Across the dislocation it grows from 0 to the Burgers vector
$\mathbf b$. The rows of atoms are at the positions $x_i$, a distance $h$ apart, and the
energy per length of the line is

$$
E = h \sum_i \gamma(\boldsymbol\delta_i)
- \frac{1}{4\pi} \iint \boldsymbol\rho(x) \cdot K \boldsymbol\rho(x') \ln |x - x'|
\, dx\, dx' ,
\qquad \boldsymbol\rho = \frac{d\boldsymbol\delta}{dx} ,
$$

$\gamma$ is the gamma surface, evaluated by its Fourier series, and $\boldsymbol\rho$ is
constant between two rows. $K$ is the energy factor of the straight dislocation in the
anisotropic crystal: the elastic energy grows by $\mathbf b \cdot K \mathbf b / 4\pi$ each
time the outer radius grows by a factor $e$. In an isotropic crystal it is $\mu / (1 - \nu)$
for the edge part and $\mu$ for the screw part. The displacement normal to the plane is not
part of the model, except for the relaxation that `fault` already contains.

If $\gamma = \gamma_u \sin^2 (\pi \delta / b)$ and the rows are close together, the core is
that of Peierls and Nabarro:

$$
\delta = b \left( \frac{1}{\pi} \arctan \frac{x}{\zeta} + \frac12 \right) , \qquad
\zeta = \frac{K b^2}{4 \pi^2 \gamma_u} .
$$

The dislocation is repeated along $x$, after 18 times the distance between its partials plus
80 half-widths. This changes the width by less than 1 %.

The core is the minimum of $E$ over all $\boldsymbol\delta_i$. A stress $\tau$ along the
Burgers vector adds the work $\tau h \sum_i \boldsymbol\delta_i \cdot \mathbf b / b$. MDAPY
follows the equilibria from the core to the same core one row further. The largest $|\tau|$
on this way is the Peierls stress. The Peierls energy is the highest energy at which
$\tau = 0$, relative to that of the core.

## See also

- [Defect energies](defect-energies.md), with `gamma_surface`, and the example [gamma
  surfaces of copper and tungsten](../examples/gamma-surface.md).
- [Dislocation cores](../analysis/dislocation-cores.md) of atoms.
- [Peierls stress of a screw dislocation in iron](../examples/peierls-stress.md), from
  atoms.

!!! quote "Please cite"
    For the model with discrete rows
    [Bulatov and Kaxiras (1997)](../reference/references.md#bulatov1997); for its use with
    gamma surfaces from first principles [Lu et al.
    (2000)](../reference/references.md#lu2000);
    for the sum over the rows of a rigid core
    [Joós and Duesbery (1997)](../reference/references.md#joos1997).
