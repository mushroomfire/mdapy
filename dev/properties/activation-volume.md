# Activation volumes

A stress can make it easier or harder for a vacancy to jump, or for any other thermally
activated event to happen. `activation_volume` tells you by how much. From the initial state
and the saddle point of the event it computes how the [elastic dipole](elastic-dipole.md)
changes on the way. With the elastic constants it also gives the activation volume tensor.

The example computes it for the jump of a vacancy in tungsten:

```python
import numpy as np

import mdapy
from mdapy.build import add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import activation_volume
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize, neb

tungsten = EAM.zhou(["W"])
unit = minimize(
    build_crystal("bcc", 3.165, elements="W"), tungsten, cell="full", max_stress=1e-6
).system
elastic = elastic_constants(unit, tungsten)
a = unit.box.matrix[0, 0]
crystal = build_crystal("bcc", a, elements="W", repeat=(4, 4, 4))


def jump(crystal):
    """The band of a vacancy at atom 0 jumping to its neighbor along [111]."""
    positions = crystal["positions"]
    neighbor = np.argmin(np.linalg.norm(positions - positions[0] - a / 2, axis=1))
    jumped = positions.copy()
    jumped[neighbor] = positions[0]
    first = add_vacancies(crystal, atoms=[0])
    second = add_vacancies(crystal.with_columns(positions=jumped), atoms=[0])
    first = minimize(first, tungsten, max_force=1e-6).system
    second = minimize(second, tungsten, max_force=1e-6).system
    return neb(first, second, tungsten, images=5, max_force=1e-4)


band = jump(crystal)
result = activation_volume(
    band.images[0], band.images[band.highest], tungsten, elastic=elastic
)
result.barrier  # eV, 1.91
result.dipole  # eV, 0.15 on the diagonal and -2.77 off it
np.trace(result.volume)  # Å³, 0.08, the activation volume
```

A stress σ lowers the barrier by $\sigma_{ij}\,\Delta V_{ij}$. To test this, the next lines
strain the box by a shear stress in the plane xy, find the band again, and compare its
barrier with the prediction:

```python
from mdapy import units
from mdapy.visualization import plot

stresses = np.linspace(-1.0, 1.0, 5)  # GPa, sigma_xy
changes = []
for sigma in stresses:
    strain = np.linalg.solve(elastic.constants, [0, 0, 0, 0, 0, sigma])
    deformation = np.eye(3) + 0.5 * strain[5] * np.array(
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    )
    strained = crystal.with_box(mdapy.Box(crystal.box.matrix @ deformation))
    strained = strained.with_columns(positions=crystal["positions"] @ deformation)
    changes.append(jump(strained).barrier - result.barrier)

with plot.style():
    fig, ax = plot.figure("single")
    ax.plot(stresses, changes, "o", label="bands in strained boxes")
    line = -2 * stresses * result.volume[0, 1] / units.EV_PER_A3_TO_GPA
    ax.plot(stresses, line, label=r"$-2\sigma_{xy}\,\Delta V_{xy}$")
    ax.set_xlabel(r"shear stress $\sigma_{xy}$ (GPa)")
    ax.set_ylabel("change of the barrier (eV)")
    ax.legend()
    plot.save(fig, "images/activation-volume", formats=("png",))
```

![The barrier of a vacancy's jump under a stress](images/activation-volume.png)

*How the barrier of a vacancy's jump along [111] in tungsten changes with a shear stress
σ_xy. The points are from bands that were found again in strained boxes. The line is the
prediction −2σ_xy ΔV_xy with ΔV_xy = −1.38 Å³. It is exact for small stresses. At 1 GPa the
barriers deviate from it by a few percent.*

## Parameters

`activation_volume(initial, saddle, calculator, *, elastic=None)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `initial` | `System` | | the initial state, a minimum of the energy, in a periodic box |
| `saddle` | `System` | | the saddle point with the same atoms in the same box, for example the highest image of a [`neb`](../simulation/neb.md) with the climbing image |
| `calculator` | `Calculator` | | computes the energy and the virial |
| `elastic` | `ElasticResult` or (6, 6) float64 | `None` | the elastic constants of the crystal in GPa, in Voigt order, from [`elastic_constants`](elastic-constants.md). They are needed for the activation volume tensor |

The function does not relax anything. Relax the initial state and find the saddle point
first, in a cell so large that the event does not feel its periodic images.

## Results

`activation_volume` returns an `ActivationVolumeResult`.

| Attribute | Type | Meaning |
|---|---|---|
| `barrier` | float64 | the energy of the saddle point minus that of the initial state, in eV |
| `dipole` | (3, 3) float64 | the elastic dipole of the saddle point minus that of the initial state, in eV. A strain ε of the box lowers the barrier by $\Delta P_{ij}\varepsilon_{ij}$ |
| `volume` | (3, 3) float64 or `None` | the activation volume tensor in Å³, if `elastic` is given. A stress σ lowers the barrier by $\sigma_{ij}\Delta V_{ij}$. The trace is the activation volume |

## Errors

`activation_volume` raises `InvalidParameter` when

- one of the states is not periodic in every direction;
- the two states differ in the number or the elements of their atoms, or in their box;
- the calculator does not compute the energy and the virial;
- the elastic constants are not of shape (6, 6), or cannot be inverted.

## Definition

If the box is strained homogeneously by ε, the energy of a configuration changes by
$-P_{ij}\varepsilon_{ij}$, where P is its elastic dipole. The barrier of an event therefore
changes by

$$
\Delta E^*(\varepsilon) - \Delta E^*(0) = -\Delta P_{ij}\,\varepsilon_{ij},
\qquad \Delta P = P^\text{saddle} - P^\text{initial}.
$$

Under a stress σ, with the compliance S, the corresponding quantity is the activation volume
tensor ([Varvenne and Clouet 2017](../reference/references.md#varvenne2017))

$$
\Delta V_{ij} = S_{ijkl}\,\Delta P_{kl} = -\frac{\partial \Delta G^*}{\partial \sigma_{ij}}.
$$

Both states are in the same box, so the stress of the perfect crystal cancels in ΔP.

!!! quote "Please cite"
    [Varvenne and Clouet (2017)](../reference/references.md#varvenne2017).
