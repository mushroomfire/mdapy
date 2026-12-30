# Elastic constants under pressure and of third order

Squeeze a crystal and its elastic constants change. `pressure_elastic_constants` relaxes a
crystal to each of a list of pressures, computes its [elastic constants](elastic-constants.md)
there, and tells you up to which pressure the crystal is mechanically stable.

`third_order_elastic_constants` needs only the crystal at rest. It strains the crystal by a
few per cent and measures how far the stress departs from Hooke's law. The constants of third
order describe this departure, and they also tell how fast the ordinary elastic constants
change with pressure.

This example computes both for tungsten and draws them:

```python
import numpy as np
from mdapy.build import build_crystal
from mdapy.calculators import EAM
from mdapy.properties.elastic import (
    pressure_elastic_constants,
    third_order_elastic_constants,
)
from mdapy.simulation import minimize
from mdapy.visualization import plot

potential = EAM.zhou(["W"])
crystal = build_crystal("bcc", 3.165, elements="W")
crystal = minimize(crystal, potential, cell="full", max_stress=1e-4).system

rest = third_order_elastic_constants(crystal, potential)
print(rest.third[0, 0, 0], rest.third[0, 0, 1])  # C111 and C112 in GPa
slopes = rest.pressure_derivatives()
print(slopes[0, 0], slopes[0, 1], slopes[3, 3])  # of C11, C12 and C44

pressures = np.linspace(0, 240, 25)  # GPa
result = pressure_elastic_constants(crystal, potential, pressures)
print(result.stability_limits())  # GPa

with plot.style():
    fig, (left, right) = plot.figure("double", nrows=1, ncols=2)
    for name, (i, j) in {"C11": (0, 0), "C12": (0, 1), "C44": (3, 3)}.items():
        (line,) = left.plot(pressures, result.constants[:, i, j], label=name)
        tangent = rest.second[i, j] + slopes[i, j] * pressures
        left.plot(pressures, tangent, ":", color=line.get_color())
    left.set_ylabel("Elastic constant (GPa)")
    c = result.constants
    right.plot(pressures, c[:, 0, 0] - c[:, 0, 1], label="C11 − C12")
    right.plot(pressures, 2 * c[:, 3, 3], label="2 C44")
    right.axhline(0, color="0.6", linewidth=0.8)
    right.axvline(result.stability_limits()[0], color="0.6", linestyle="--")
    right.set_ylabel("Stiffness (GPa)")
    for ax, label in ((left, "a"), (right, "b")):
        ax.set_xlabel("Pressure (GPa)")
        ax.legend()
        plot.panel_label(ax, label)
    fig.savefig("images/elastic-pressure.png", dpi=200)
```

```text
-4127.693136451857 -1146.0068800746658
5.334394598969588 4.448899940691861 1.6691366394398393
[178.31650746]
```

![Elastic constants of tungsten against pressure, and where it becomes unstable](images/elastic-pressure.png)

*Tungsten under pressure, with the EAM potential of Zhou et al. a: The elastic constants
(solid) and the straight lines that the constants of third order predict from the crystal at
rest (dotted). C44 follows its line to the end. C11 leaves it at about 20 GPa. b: The two
stiffnesses against a change of shape. C11 − C12 falls to zero at 178 GPa (dashed line). Above
this pressure the cube lowers its enthalpy when it becomes longer along one axis and shorter
along the other two, the strain that leads from bcc to fcc on the Bain path. This limit belongs to the potential,
which was made for metals near zero pressure. Such a curve therefore also shows how far you
can trust a potential.*

## Which constants these are

Under pressure there is more than one definition of the elastic constants, and their values
differ by the pressure. MDAPY returns the **stress–strain coefficients** $B$, also called Birch
coefficients: the change of the stress per small strain of the compressed crystal. They
determine

- the speed of sound under pressure;
- the bulk modulus $-V\,dP/dV$ and all other moduli of an `ElasticResult`;
- the stability of the crystal.

[`elastic_constants`](elastic-constants.md) returns the same coefficients when you give it a
compressed crystal, and so do the [finite-temperature](thermal-elastic.md) functions.

The other common definition takes the second derivatives $C$ of the energy with respect to the
Lagrangian strain. For a cubic crystal under a pressure $P$ they are $C_{11} = B_{11} + P$,
$C_{12} = B_{12} - P$ and $C_{44} = B_{44} + P$. The two agree at zero pressure. When you
compare with a paper, check which definition it uses.

## Parameters

### Under pressure

`pressure_elastic_constants(system, calculator, pressures, *, strain=1e-3, max_force=1e-4, max_stress=1e-3, max_steps=5000, symmetry=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal, periodic in every direction, with a `mass` or an `element` column. You do not have to relax it first |
| `calculator` | `Calculator` | | | computes energies, forces and the virial |
| `pressures` | (P,) float64 | | GPa | the pressures. Negative ones pull the crystal apart. The crystal relaxes to each pressure from the one before, so list them in the order of the path |
| `strain` | float64 | 1e-3 | | the size of the strains, as in [`elastic_constants`](elastic-constants.md#parameters) |
| `max_force` | float64 | 1e-4 | eV/Å | the largest force left at the end of each relaxation |
| `max_stress` | float64 | 1e-3 | GPa | the largest difference between the pressure of the relaxed crystal and the wanted one |
| `max_steps` | int32 | 5000 | | the largest number of steps of each relaxation |
| `symmetry` | bool or `None` | `None` | | whether to use the symmetry of the crystal, found by [spglib](../analysis/space-group.md). `None` means `True` |

A crystal that has lost its stability would turn into another structure as soon as its box can
change its shape. With `symmetry`, MDAPY therefore keeps the box of a cubic crystal cubic, so
that you can follow the constants beyond the limit. Other crystals relax with
`cell="full"` of [`minimize`](../simulation/minimize.md).

### Of third order

`third_order_elastic_constants(system, calculator, *, strain=0.02, relax=True, max_force=1e-4, max_steps=5000, symmetry=None)`

| Name | Type | Default | Unit | Meaning |
|---|---|---|---|---|
| `system` | `System` | | | the crystal, periodic in every direction. Relax its box first |
| `calculator` | `Calculator` | | | computes the virial, and to relax the positions also energies and forces |
| `strain` | float64 | 0.02 | | the larger of the two sizes $h$ of the strains, as the norm of the strain tensor. The other size is $h/2$ |
| `relax` | bool | `True` | | whether the atoms relax in each strained box or keep their places in it |
| `max_force` | float64 | 1e-4 | eV/Å | the largest force left at the end of each relaxation. The limit is 10<sup>−4</sup> of the largest force that the strain makes, if this is smaller than `max_force`, but never below 10<sup>−3</sup> `max_force` |
| `max_steps` | int32 | 5000 | | the largest number of steps of each relaxation |
| `symmetry` | bool or `None` | `None` | | whether to use the symmetry of the crystal. `None` means `True` |

MDAPY finds the strains that are needed from the symmetry of the crystal. A cubic crystal such
as copper or silicon needs 9 cells, hcp needs 19, and a crystal without symmetry 45. The
symmetry works for every crystal class.

**With DFT.** Three things matter:

- The constants of third order come from second differences of the stress, which enlarge its
  noise. With an error of 0.001 GPa in each stress, the constants of a cubic crystal are uncertain
  by about 40 GPa at `strain=0.02` and by 12 GPa at `strain=0.04`. Use a strain of 0.03 to 0.05, and
  converge the [self-consistent field](../dft/scf.md) tightly.
- [`DFT`](../dft/dft.md) keeps the k-point mesh of `system` for all strains and all pressures. If
  you compress the crystal by a lot, choose a mesh that is dense enough for the smallest cell.
  `VASP` does not keep the mesh, so give it `kpoints`.
- For the third order, the atoms of the crystal without strain relax until their forces are below
  1 % of `max_force`. If the atoms are free to move and the forces are not that exact, set a
  larger `max_force`.

**With a potential that ends abruptly at its cutoff**, neighbors that cross the cutoff under the
strains spoil the third order more than the second. The estimated errors show it: they no longer
fall when you halve `strain`.

## Results

### Under pressure { #results-under-pressure }

`pressure_elastic_constants` returns a `PressureElasticResult` with one entry for each pressure:

| Attribute or method | Type | Unit | Meaning |
|---|---|---|---|
| `pressures` | (P,) float64 | GPa | the pressures |
| `volumes` | (P,) float64 | Å<sup>3</sup> | the volumes per atom |
| `constants` | (P, 6, 6) float64 | GPa | the elastic constants in Voigt order xx, yy, zz, yz, xz, xy |
| `stability` | (P,) float64 | GPa | the smallest stiffness of the crystal against any strain. The crystal is unstable where it is negative |
| `stability_limits()` | (M,) float64 | GPa | the pressures at which `stability` changes its sign, on straight lines between the pressures that you gave. Empty if it does not |
| `results` | tuple of `ElasticResult` | | the elastic constants at each pressure, with the [moduli](elastic-constants.md#results), the sound velocities and the softest strains |
| `systems` | tuple of `System` | | the relaxed crystals |

If the crystal does not relax to a pressure, or loses its symmetry on the way, MDAPY warns and
returns the pressures before it. This is what happens when you pull a crystal beyond its ideal
strength: it has no volume any more at which it can hold the tension.

To see how the crystal gives way, look at its softest strain:

<!-- skip-test -->
```python
last = result.results[-1]
stiffnesses, strains = last.strain_modes()
strains[0]  # (3, 3), the strain with the smallest stiffness, stiffnesses[0]
last.sound_velocities(result.systems[-1], [1, 1, 0])  # km/s, NaN for an unstable wave
```

### Of third order { #results-of-third-order }

`third_order_elastic_constants` returns a `ThirdOrderElasticResult`:

| Attribute or method | Type | Meaning |
|---|---|---|
| `second` | (6, 6) float64 | the elastic constants of second order $C_{ij}$ in GPa, from the same strains. For a crystal at rest, they are those of `elastic_constants` |
| `third` | (6, 6, 6) float64 | the elastic constants of third order $C_{ijk}$ in GPa, in Voigt order |
| `second_errors`, `third_errors` | (6, 6) and (6, 6, 6) float64 | estimates of their errors in GPa: how far the constants are from what the smaller strain alone gives. They are usually much larger than the true errors |
| `stress` | (3, 3) float64 | the stress of the crystal in GPa, which should be zero |
| `cells` | int32 | the number of cells computed |
| `pressure_derivatives()` | (6, 6) float64 | the derivatives of the elastic constants, as `pressure_elastic_constants` returns them, with respect to pressure. They have no unit |
| `bulk_modulus_derivative()` | float64 | the derivative $B'$ of the bulk modulus with respect to pressure, as in an [equation of state](../analysis/fitting/equation-of-state.md) |

To check `strain`, look at `third_errors`. If the largest is more than a few per cent of the
largest constant, use half the strain. If the errors grow when you do this, noise dominates, and
a larger strain or a tighter convergence is better.

## Definition

**Third order.** A cell of volume $V$ is deformed by the Lagrangian strain $\eta$, which means
that it is multiplied by $F = \sqrt{1 + 2\eta}$, and its atoms relax. The energy per volume and its
derivative, the second Piola–Kirchhoff stress $S$, are

$$
\frac{E(\eta)}{V} = \frac{E(0)}{V} + S_i(0)\,\eta_i + \tfrac12 C_{ij}\,\eta_i\eta_j
+ \tfrac16 C_{ijk}\,\eta_i\eta_j\eta_k + \dots, \qquad
S = \det(F)\, F^{-1}\sigma F^{-1},
$$

with a sum over repeated indices. The indices run over the Voigt components, with engineering
shears, and $\sigma$ is the stress of the deformed crystal, positive under tension
([Brugger (1964)](../reference/references.md#brugger1964)). For each direction $n$ of the
strain, MDAPY computes $S$ at $\eta = \pm h n$ and $\pm h n / 2$. The differences

$$
\frac{S_i(tn) - S_i(-tn)}{2t} = C_{ij}\, n_j + O(t^2), \qquad
\frac{S_i(tn) + S_i(-tn) - 2S_i(0)}{t^2} = C_{ijk}\, n_j n_k + O(t^2)
$$

at $t = h$ and $t = h/2$ are extrapolated to $t = 0$. The constants are fitted to them by least
squares, among all those that have the symmetry of the crystal.

**Under pressure.** With the stress $\sigma$ of the compressed crystal and a small strain
$\varepsilon$ of it, the stress–strain coefficients are

$$
B_{ijkl} = \frac{\partial \sigma_{ij}}{\partial \varepsilon_{kl}}
= C_{ijkl} - P(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk} - \delta_{ij}\delta_{kl}),
$$

where $i, j, k, l$ are Cartesian indices, $C_{ijkl}$ are the second derivatives of the energy
with respect to the Lagrangian strain of the compressed crystal, and $\delta_{ik}$ is 1 for
$i = k$ and 0 otherwise ([Barron and Klein (1965)](../reference/references.md#barron1965)). The
velocities $v$ of sound along a unit vector $\mathbf n$ in a crystal of density $\rho$ are the
solutions of

$$
\det\left(B_{ijkl}\, n_j n_l - \rho v^2 \delta_{ik}\right) = 0 .
$$

**Stability.** The crystal is stable if every small strain costs enthalpy, that is, if
$\varepsilon_{ij} B_{ijkl}\, \varepsilon_{kl}$ is positive for all of them ([Wang et al.
(1995)](../reference/references.md#wang1995)). `stability` is the smallest eigenvalue of $B$ as a
map between symmetric tensors. For a cubic crystal the eigenvalues are $B_{11} + 2B_{12}$,
$B_{11} - B_{12}$ and $2B_{44}$, so the conditions are

$$
B_{11} + 2B_{12} > 0, \quad B_{11} - B_{12} > 0, \quad B_{44} > 0
\quad\Longleftrightarrow\quad
C_{11} + 2C_{12} + P > 0, \quad C_{11} - C_{12} - 2P > 0, \quad C_{44} - P > 0 .
$$

They cover strains that are the same in every cell of the crystal. A crystal can become unstable
earlier by a wave of short length, which shows as an imaginary frequency of its
[phonons](phonons.md). It can also turn into a structure of lower enthalpy long before it becomes
unstable.

**Pressure derivatives.** A small increase of the pressure strains the crystal by
$e = -B^{-1}\mathbf 1$ per unit of pressure. The new constants follow from $C_{ijk}$, and from
the turn of the axes and the change of the volume by $e$. For a cubic crystal at zero pressure

$$
\begin{aligned}
B_{11}' &= -\frac{2C_{11} + 2C_{12} + C_{111} + 2C_{112}}{C_{11} + 2C_{12}}, \\
B_{12}' &= \frac{C_{11} + C_{12} - 2C_{112} - C_{123}}{C_{11} + 2C_{12}}, \\
B_{44}' &= -\frac{C_{11} + 2C_{12} + C_{44} + C_{144} + 2C_{155}}{C_{11} + 2C_{12}}.
\end{aligned}
$$

## Errors

Both functions raise `InvalidParameter` when

- the box is not periodic in every direction, so also for a [sheet](sheets.md);
- `strain` is not positive, or is more than 0.2 for the third order;
- the calculator does not compute the properties that are needed;
- the relaxation of a strained cell does not converge within `max_steps`.

`pressure_elastic_constants` also raises it when `pressures` is empty or not finite, or when the
crystal does not relax to the first pressure. The methods `pressure_derivatives` and
`bulk_modulus_derivative` raise it when the stress of the crystal is not hydrostatic.
