# Elastic dipoles

A point defect strains the crystal around it: a vacancy pulls the neighbors in, and an
interstitial pushes them apart. The elastic dipole describes this strain field by a single
tensor. `elastic_dipole` computes it for a vacancy, an interstitial or a solute, from the
stress that the defect causes in the box of the perfect crystal.

With the elastic dipole you know how the energy of the defect changes when the crystal is
strained. If you also give the elastic constants, you get the relaxation volume.

```python
import numpy as np
from mdapy.build import add_interstitials, add_vacancies, build_crystal
from mdapy.calculators import EAM
from mdapy.properties.defects import elastic_dipole
from mdapy.properties.elastic import elastic_constants
from mdapy.simulation import minimize

tungsten = EAM.zhou(["W"])
unit = minimize(
    build_crystal("bcc", 3.165, elements="W"), tungsten, cell="full", max_stress=1e-6
).system
elastic = elastic_constants(unit, tungsten)
a = unit.box.matrix[0, 0]
perfect = build_crystal("bcc", a, elements="W", repeat=(8, 8, 8))  # 1024 sites

vacancy = add_vacancies(perfect, atoms=[0])
result = elastic_dipole(perfect, vacancy, tungsten, elastic=elastic)
result.dipole  # eV, -2.32 on the diagonal
np.trace(result.relaxation_volume)  # Å³, -1.20

# a dumbbell along [111] at the site of atom 0
site = perfect["positions"][0]
step = 0.8 * np.ones(3) / np.sqrt(3)
dumbbell = add_interstitials(
    add_vacancies(perfect, atoms=[0]), "W", positions=[site + step, site - step]
)
result = elastic_dipole(perfect, dumbbell, tungsten, elastic=elastic)
result.dipole  # eV, 44.7 on the diagonal and 15.0 off it
np.trace(result.relaxation_volume)  # Å³, 23.1
```

As soon as the cell contains the strongly distorted region around the defect, the dipole
hardly depends on the size of the cell. Here a few hundred sites are enough:

```python
from mdapy.visualization import plot

sizes, dipoles = [], []
for n in (3, 4, 5, 6, 8, 10):
    perfect = build_crystal("bcc", a, elements="W", repeat=(n, n, n))
    site = perfect["positions"][0]
    vacancy = add_vacancies(perfect, atoms=[0])
    dumbbell = add_interstitials(vacancy, "W", positions=[site + step, site - step])
    p = elastic_dipole(perfect, dumbbell, tungsten).dipole
    q = elastic_dipole(perfect, vacancy, tungsten).dipole
    sizes.append(len(perfect))
    dipoles.append((p[0, 0], p[0, 1], q[0, 0]))

with plot.style():
    fig, ax = plot.figure("single")
    for values, label in zip(np.transpose(dipoles), ["dumbbell, $P_{xx}$",
                                                     "dumbbell, $P_{xy}$",
                                                     "vacancy, $P_{xx}$"]):  # fmt: skip
        ax.plot(sizes, values, "o-", label=label)
    ax.set_xscale("log")
    ax.set_xlabel("sites of the cell")
    ax.set_ylabel("elastic dipole (eV)")
    ax.legend()
    plot.save(fig, "images/elastic-dipole", formats=("png",))
```

![Elastic dipoles of tungsten's defects](images/elastic-dipole.png)

*The elastic dipoles of a [111] dumbbell and of a vacancy in tungsten against the number of
sites in the cell, from 54 to 2000. From 432 sites on they change by less than 0.2 %.*

The dipole of the vacancy is negative, because it pulls the crystal in. That of the dumbbell
is positive. In tungsten it pushes more along its axis than across it.

## Parameters

`elastic_dipole(perfect, defect, calculator, *, elastic=None, relax=True, max_force=1e-4, max_steps=10000)`

| Name | Type | Default | Meaning |
|---|---|---|---|
| `perfect` | `System` | | the perfect crystal in a periodic box, best with its relaxed lattice constant |
| `defect` | `System` | | the crystal with the defect, in the same box |
| `calculator` | `Calculator` | | computes the energy, the forces and the virial |
| `elastic` | `ElasticResult` or (6, 6) float64 | `None` | the elastic constants of the perfect crystal in GPa, in Voigt order, from [`elastic_constants`](elastic-constants.md). They are needed for the relaxation volume |
| `relax` | bool | `True` | whether to relax the atoms of both crystals in their box. Use `False` for a structure that must stay as it is, such as the saddle point of a [path](../simulation/neb.md) |
| `max_force` | float64 | 1e-4 | the largest force in eV/Å left after a relaxation |
| `max_steps` | int32 | 10000 | the largest number of steps of each relaxation |

Build the defect with the [structure builder](../structures/build/defects.md). The cell must
be so large that the strongly distorted region around the defect is far from that of its
periodic images. The box always stays that of the perfect crystal.

## Results

`elastic_dipole` returns an `ElasticDipoleResult`.

| Attribute | Type | Meaning |
|---|---|---|
| `dipole` | (3, 3) float64 | the elastic dipole in eV, positive for a defect that pushes the crystal apart |
| `relaxation_volume` | (3, 3) float64 or `None` | the relaxation volume tensor in Å³, if `elastic` is given. Its trace is the relaxation volume |
| `system` | `System` | the crystal with the defect, relaxed in the box of the perfect one |

The relaxation volume is the change of the volume when the crystal around the defect can
expand or shrink freely. To get the formation volume, add the volume of an atom for a
vacancy, or subtract it for an interstitial.

## Errors

`elastic_dipole` raises `InvalidParameter` when

- one of the crystals is not periodic in every direction, or their boxes differ;
- the calculator does not compute the energy, the forces and the virial;
- a relaxation does not converge within `max_steps`;
- the elastic constants are not of shape (6, 6), or cannot be inverted.

## Definition

In the box of the perfect crystal, of volume V, the defect causes a mean stress
$\bar\sigma_{ij}$. After subtracting the stress of the perfect crystal, the elastic dipole
is

$$
P_{ij} = -V\,\bar\sigma_{ij}.
$$

In linear elasticity this is the first moment of the forces that the defect exerts on the
crystal around it. The interaction of the defect with its periodic images does not change
the mean stress, so the dipole does not depend on the size of the cell ([Varvenne and Clouet
2017](../reference/references.md#varvenne2017)).

If the crystal is strained homogeneously by $\varepsilon$, the energy of the defect changes
by $-P_{ij}\varepsilon_{ij}$. If the crystal is free of stress, the defect strains it, and
the relaxation volume tensor is

$$
\Delta V_{ij} = S_{ijkl}\,P_{kl},
$$

where $S$ is the elastic compliance ([Clouet et al.
2018](../reference/references.md#clouet2018)).

!!! quote "Please cite"
    [Varvenne and Clouet (2017)](../reference/references.md#varvenne2017),
    [Clouet et al. (2018)](../reference/references.md#clouet2018).
