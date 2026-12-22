# Peierls–Nabarro model

`peierls_nabarro` gives the core of a straight dislocation that spreads over its glide
plane, from two inputs that small calculations give: the energy of slip in the plane and the
elastic constants. It gives the width of the core or the distance between its partials, and
the order of magnitude of the stress that moves it. `gamma_surface` gives the energy of
[every slip in a plane](defect-energies.md).

!!! warning "The Peierls stress is an order of magnitude"
    The Peierls energy and stress compare materials and characters; they do not give a number
    to rely on. They fall exponentially with the width of the core, and depend on the form in
    which the elastic energy is made discrete (see [below](#how-far-the-peierls-stress-goes)).
    The disregistry and the width hardly do. For a number, move the dislocation
    [in a crystal of atoms](../examples/peierls-stress.md).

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

The disregistry against that of relaxed atoms, and the stress on the way to the next row:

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

*Left: the slip across the glide plane of the edge dislocation of nickel, over the Burgers
vector, in the model and between relaxed atoms with the same potential. Right: the stress
that holds the screw dislocation on its way from one row of atoms to the next; its largest
value is the Peierls stress.*

## Parameters

`peierls_nabarro(fault, burgers, line, elastic, spacing, *, orientation=None, axis="z",
peierls=True)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `fault` | `GammaSurfaceResult` or `StackingFaultResult` | | | the energy of slip: the gamma surface of the plane, or the curve of `stacking_fault_energy` along the Burgers vector over a whole period, which leaves out slip to the side and so partials |
| `burgers` | (3,) float64 | | Å | the Burgers vector, a period of `fault`, in the Cartesian axes of its crystal |
| `line` | (3,) float64 | | | the direction of the line in the plane, in the same Cartesian axes; any length |
| `elastic` | array_like of float64 | | GPa | (C11, C12, C44) of a cubic crystal or the (6, 6) Voigt matrix of any |
| `spacing` | float64 | | Å | the distance between the rows of atoms along the line in one plane of atoms |
| `orientation` | (3, 3) | the same axes | | the directions, in the axes of `elastic`, along x, y and z of the crystal of `fault` |
| `axis` | int32 or str | `"z"` | | the Cartesian axis normal to the plane, as for `fault` |
| `peierls` | bool | `True` | | move the dislocation to the next row, for the Peierls energy and stress; without, the core alone in less time |

The `spacing` is the area per atom of the plane over the period along the line:

| Plane and Burgers vector | Edge | Screw | 60° |
|---|---|---|---|
| fcc and diamond {111}, a/2⟨110⟩ | a/√8 | a√6/4 | a√6/4 |
| bcc {110}, a/2⟨111⟩ | a√3/6 | a√6/3 | |
| hcp (0001), a/3⟨11-20⟩ | a/2 | a√3/2 | a√3/2 |

In diamond the planes of the shuffle set are far apart and those of the glide set close
together; `height` of `gamma_surface` chooses between them.

## Results

A `PeierlsNabarroResult`:

| Attribute | Type | Meaning |
|---|---|---|
| `x` | (M,) float64 | the positions of the rows of atoms across the line in Å, along the normal × `line`, 0 at the center of the core |
| `disregistry` | (M, 3) float64 | the displacement of the plane above relative to that below in Å, from 0 to the Burgers vector |
| `burgers` | (3,) float64 | the Burgers vector, as given |
| `width` | float64 | the distance in Å between the places where a quarter and three quarters of the Burgers vector are reached: twice the half-width of a compact core, the distance between the partials of a split one |
| `misfit_energy` | float64 | the energy of the misfit across the plane in eV/Å |
| `position` | (Q,) float64 or None | the positions of the center on its way to the next row in Å, from 0 to `spacing` |
| `stress` | (Q,) float64 or None | the shear stress along the Burgers vector that holds it there in GPa |
| `peierls_energy` | float64 or None | the barrier to the next row without stress in eV/Å, an order of magnitude |
| `peierls_stress` | float64 or None | the largest `stress` in size in GPa, an order of magnitude |

[`plot.disregistry`](../analysis/visualization/plots.md) draws the core, as it does that of
[atoms](../analysis/dislocation-cores.md).

The distances between the partials, in Å, of this model, of the elastic forces between two
partial lines, and of relaxed atoms by the [dislocation analysis](../analysis/dislocations.md),
with the potentials of Zhou et al.:

| Dislocation | Model | Elasticity | Atoms |
|---|---|---|---|
| Al edge | 51.6 | 45.8 | 46.0 |
| Al screw | 24.7 | 17.9 | 21.1 |
| Ni edge | 25.1 | 23.9 | 25.3 |
| Ni screw | 11.3 | 9.2 | 12.9 |

In silicon, with the potential of Stillinger and Weber, dislocations of the shuffle set stay
compact: the screw is 2.4 Å wide with a Peierls stress of 2.4 GPa, the 60° dislocation 4.8 Å
with 1.4 GPa.

## How far the Peierls stress goes

The discrete rows of atoms resist the motion, and there is no single way to give the elastic
energy between them. For a sinusoidal energy of slip, rows a Burgers vector apart and a
half-width $\zeta$ that the continuous model would give, three choices that agree for wide
cores have the Peierls stresses, over $K$ (defined below):

| ζ / spacing | This function | \|sin\| | cut at the zone edge | Joós and Duesbery |
|---|---|---|---|---|
| 0.5 | 0.046 | 0.027 | 0.019 | 0.044 |
| 0.75 | 0.014 | 0.0060 | 0.0036 | 0.0090 |
| 1 | 4.2e-3 | 1.3e-3 | 7.2e-4 | 1.9e-3 |
| 1.5 | 2.8e-4 | 5.8e-5 | 2.9e-5 | 8.1e-5 |
| 2 | 1.5e-5 | 2.6e-6 | 1.2e-6 | 3.5e-6 |

This function spreads the Burgers vector evenly between two rows, as Bulatov and Kaxiras do;
`|sin|` takes the energy of a wave of $k$ from springs between rows, and the third keeps
$|k|$ up to the shortest wave of the rows. The last column is the sum of the misfit energy
over the rows for the core of the continuous model, moved rigidly. They differ by up to an
order of magnitude at a half-width of two rows.

A split core adds more: its partials meet the rows out of step, and small changes of the
gamma surface change the stress. From 12 × 18 to 24 × 36 points that of the nickel screw
varied between 2 and 8 MPa, while its width changed by 0.1 Å. Stresses below a few MPa say
only that the dislocation moves with ease.

The model holds for cores that spread in one plane. The screw dislocation of bcc metals
does not: its core lies in three planes, and it needs
[atoms](../examples/peierls-stress.md).

## Errors

`InvalidParameter` for a Burgers vector or line out of the plane, a Burgers vector that is
not a period of `fault` or not along its curve, a curve that does not span a whole period, a
`spacing` that is not positive, an `orientation` that is not orthogonal, and:

- a stacking fault without positive energy, whose partials would part for ever. Potentials of
  short range give such faults: with that of Stillinger and Weber the fault of the glide set of
  silicon has no energy at all;
- a core too wide for 2000 rows: the energy of slip is very low, or the `spacing` far too
  small;
- a core or its way to the next row that is not found; `peierls=False` gives the core alone.

## Definition

Between the crystal above the plane and that below, the disregistry $\boldsymbol\delta(x)$
grows from 0 to the Burgers vector $\mathbf b$. On rows $x_i$ a distance $h$ apart the energy
per length of the line is

$$
E = h \sum_i \gamma(\boldsymbol\delta_i)
- \frac{1}{4\pi} \iint \boldsymbol\rho(x) \cdot K \boldsymbol\rho(x') \ln |x - x'|
\, dx\, dx' ,
\qquad \boldsymbol\rho = \frac{d\boldsymbol\delta}{dx} ,
$$

with $\gamma$ the gamma surface, by its Fourier series, and $\boldsymbol\rho$ constant between
two rows. $K$ is the energy factor of the straight dislocation in the anisotropic crystal, for
which the elastic energy grows by $\mathbf b \cdot K \mathbf b / 4\pi$ for each factor $e$ of
the outer radius: in an isotropic one $\mu / (1 - \nu)$ for the edge part and $\mu$ for the
screw part. The displacement normal to the plane is left out, but for what the relaxation of
`fault` holds of it.

For $\gamma = \gamma_u \sin^2 (\pi \delta / b)$ and rows close together the core is that of
Peierls and Nabarro,

$$
\delta = b \left( \frac{1}{\pi} \arctan \frac{x}{\zeta} + \frac12 \right) , \qquad
\zeta = \frac{K b^2}{4 \pi^2 \gamma_u} .
$$

The dislocation repeats along $x$ after 18 distances between its partials and 80
half-widths, which changes the width by less than 1 %. The core is the minimum of $E$ over all
$\boldsymbol\delta_i$. Under a stress $\tau$ along the Burgers vector the work
$\tau h \sum_i \boldsymbol\delta_i \cdot \mathbf b / b$ is added, and the equilibria are
followed from the core to the same one row further. The largest $|\tau|$ on the way is the
Peierls stress, and the highest energy where $\tau = 0$, above that of the core, the Peierls
energy.

## See also

- [Defect energies](defect-energies.md), with `gamma_surface`, and the example
  [gamma surfaces of copper and tungsten](../examples/gamma-surface.md).
- [Dislocation cores](../analysis/dislocation-cores.md) of atoms.
- [Peierls stress of a screw dislocation in iron](../examples/peierls-stress.md), from atoms.

!!! quote "Please cite"
    For the model with discrete rows
    [Bulatov and Kaxiras (1997)](../reference/references.md#bulatov1997); for its use with
    gamma surfaces from first principles [Lu et al. (2000)](../reference/references.md#lu2000);
    for the sum over the rows of a rigid core
    [Joós and Duesbery (1997)](../reference/references.md#joos1997).
