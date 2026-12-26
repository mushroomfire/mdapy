# Activation volumes

`mdapy.properties.defects.activation_volume(initial, saddle, calculator)` gives how a
stress changes the barrier of a thermally activated event, such as the jump of a
vacancy: the change of the [elastic dipole](elastic-dipole.md) from the initial state to
the saddle point, and with the elastic constants the activation volume tensor.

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

A stress σ lowers the barrier by $\sigma_{ij}\,\Delta V_{ij}$: under a shear stress in the
plane xy, the barriers of bands found again in boxes strained by it follow the line of
the activation volume:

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

*The change of the barrier of a vacancy's jump along [111] in tungsten under a shear
stress σ_xy, from bands found again in boxes strained by it, and the line of the
activation volume, −2σ_xy ΔV_xy with ΔV_xy = −1.38 Å³. The line is the slope at zero
stress; at 1 GPa the barriers bend from it by a few percent, the next order in the
stress.*

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `initial` | `System` | | the initial state, a minimum of the energy, periodic |
| `saddle` | `System` | | the saddle point, the same atoms in the same box, such as the image of highest energy of [`neb`](../simulation/neb.md) with the climbing image |
| `calculator` | `Calculator` | | computes the energy and the virial |
| `elastic` | `ElasticResult` or (6, 6) float64 | `None` | the elastic constants of the crystal in GPa, Voigt order, as [`elastic_constants`](elastic-constants.md) gives them, for the activation volume tensor |

The two states are taken as they are, in their box: relax the initial state and find the
saddle point first, in a cell large enough for the event to be far from its images.

## Results

`activation_volume` returns an `ActivationVolumeResult`.

| Attribute | Type | Meaning |
|---|---|---|
| `barrier` | float64 | the energy of the saddle point less that of the initial state, eV |
| `dipole` | (3, 3) float64 | the elastic dipole of the saddle point less that of the initial state, eV; a strain ε of the box lowers the barrier by $\Delta P_{ij}\varepsilon_{ij}$ |
| `volume` | (3, 3) float64 or `None` | with `elastic`, the activation volume tensor in Å³; a stress σ lowers the barrier by $\sigma_{ij}\Delta V_{ij}$; its trace is the activation volume |

## Errors

`activation_volume` raises `InvalidParameter` if a state is not periodic in every
direction, the two states differ in the number or the elements of their atoms or in their box, the calculator does not
compute the energy and the virial, or the elastic constants are not (6, 6) or cannot be
inverted.

## Definition

The energy of a configuration under a homogeneous strain ε of its box changes by
$-P_{ij}\varepsilon_{ij}$, P its elastic dipole, so that the barrier of an event changes
by

$$
\Delta E^*(\varepsilon) - \Delta E^*(0) = -\Delta P_{ij}\,\varepsilon_{ij},
\qquad \Delta P = P^\text{saddle} - P^\text{initial},
$$

and under a stress σ, with the compliance S,

$$
\Delta V_{ij} = S_{ijkl}\,\Delta P_{kl} = -\frac{\partial \Delta G^*}{\partial \sigma_{ij}},
$$

the activation volume tensor
([Varvenne and Clouet 2017](../reference/references.md#varvenne2017)). Both states are
in the same box, so that the stress of the perfect crystal drops out of ΔP.

!!! quote "Please cite"
    [Varvenne and Clouet (2017)](../reference/references.md#varvenne2017).
