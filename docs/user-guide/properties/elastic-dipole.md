# Elastic dipoles

`mdapy.properties.defects.elastic_dipole(perfect, defect, calculator)` gives the elastic
dipole of a point defect, such as a vacancy, an interstitial or a solute: the stress the
defect leaves in the box of the perfect crystal, times its volume. It is what the defect
does to the crystal around it: with the elastic constants, its relaxation volume, and
the energy of its interaction with a strain.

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

The dipole converges with the size of the cell as the defect's own region does, here
with a few hundred sites:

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

*The elastic dipoles of a [111] dumbbell and of a vacancy in tungsten against the sites
of the cell, from 54 to 2000: from 432 sites on they move by less than 0.2 %.*

## Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `perfect` | `System` | | the perfect crystal, periodic, best in the box of its relaxed lattice |
| `defect` | `System` | | the crystal with the defect, in the same box |
| `calculator` | `Calculator` | | computes the energy, the forces and the virial |
| `elastic` | `ElasticResult` or (6, 6) float64 | `None` | the elastic constants of the perfect crystal in GPa, Voigt order, as [`elastic_constants`](elastic-constants.md) gives them, for the relaxation volume |
| `relax` | bool | `True` | relax the positions of both crystals in their box; `False` takes them as they are, such as a saddle point of a [path](../simulation/neb.md) |
| `max_force` | float64 | 1e-4 | convergence of the minimizations in eV/Å |
| `max_steps` | int32 | 10000 | largest number of steps of each minimization |

The box stays that of the perfect crystal: the dipole is the stress the defect leaves in
it. Build the defect with the [structure builder](../build/defects.md), in a cell large
enough that its own region, where the crystal is far from linear elasticity, is far from
its images.

## Results

`elastic_dipole` returns an `ElasticDipoleResult`.

| Attribute | Type | Meaning |
|---|---|---|
| `dipole` | (3, 3) float64 | the elastic dipole in eV, positive for a defect that pushes the crystal apart |
| `relaxation_volume` | (3, 3) float64 or `None` | with `elastic`, the relaxation volume tensor in Å³; its trace is the relaxation volume |
| `system` | `System` | the crystal with the defect, relaxed in the box of the perfect one |

A vacancy pulls the crystal in: its dipole is negative. A dumbbell pushes it apart, more
along its axis than across in tungsten. The relaxation volume is the change of volume of
a crystal free of stress around the defect: with that of the atom removed or added, the
formation volume.

## Errors

`elastic_dipole` raises `InvalidParameter` if a crystal is not periodic in every
direction, the two boxes differ, the calculator does not compute the energy, the forces
and the virial, a minimization does not converge, or the elastic constants are not
(6, 6) or cannot be inverted.

## Definition

In the box of the perfect crystal of volume V, the defect leaves a mean stress
$\bar\sigma_{ij}$, and its elastic dipole is

$$
P_{ij} = -V\,\bar\sigma_{ij},
$$

the stress of the perfect crystal subtracted. In linear elasticity it is the first moment
of the forces the defect exerts on the crystal around it, and the interactions of the
defect with its images do not change the mean stress, so that it does not depend on the
size of the cell
([Varvenne and Clouet 2017](../../reference/references.md#varvenne2017)). The energy of
the defect under a homogeneous strain $\varepsilon$ changes by $-P_{ij}\varepsilon_{ij}$,
and in a crystal free of stress it strains the box by

$$
\Delta V_{ij} = S_{ijkl}\,P_{kl},
$$

the relaxation volume tensor, $S$ the elastic compliance
([Clouet et al. 2018](../../reference/references.md#clouet2018)).

!!! quote "Please cite"
    [Varvenne and Clouet (2017)](../../reference/references.md#varvenne2017),
    [Clouet et al. (2018)](../../reference/references.md#clouet2018).
